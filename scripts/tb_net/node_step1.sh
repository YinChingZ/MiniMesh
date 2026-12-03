#!/bin/bash
# Remote worker for step1_prep_nodes.sh. No user-provided interface names.
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/sbin:/sbin LC_ALL=C
mode=$1
n=$2
ctrl_prefix=${3:-192.0.2.10}
[[ $n =~ ^[1-7]$ ]]
ip="${ctrl_prefix}${n}"
source_ip="${ctrl_prefix}1"
service='Thunderbolt Bridge'
pref=/VirtualNetworkInterfaces/Bridge/bridge0
state=/var/db/minimesh-gate8a-step1
ports=(en2 en3 en4)
fail() { echo "STOP mini0$n: $*" >&2; exit 1; }

control() {
    [[ $(hostname -s) == "mini0$n" && $(ipconfig getifaddr en0) == "$ip" ]] || fail 'control IP/host'
    local dev
    dev=$(route -n get "$source_ip" | awk '/interface:/ {print $2}')
    [[ $dev == en0 || ( $n == 1 && $dev == lo0 ) ]] || fail 'return route'
}
# Both configured and live member lists must contain only audited TB devices.
members() {
    local dev result=-
    while read -r dev; do
        case "$dev" in en2|en3|en4) ;; *) fail "unexpected bridge member [$dev]" ;; esac
        result="${result},$dev"
    done
    echo "$result"
}
configured() {
    local settings
    settings=$(scutil --prefs <<< "get $pref
d.show")
    awk '/^  Interfaces : <array> \{$/ {found++; inside=1; next}
         inside && /^  }$/ {inside=0; next}
         inside {if ($1 !~ /^[0-9]+$/ || $2 != ":" || NF != 3) exit 1; print $3}
         END {if (found!=1 || inside) exit 1}' <<< "$settings" | members
}
live() {
    local devices
    devices=$(ifconfig -l)
    if [[ " $devices " == *' bridge0 '* ]]; then
        ifconfig bridge0 | awk '$1=="member:" {print $2}' | members
    else
        echo -
    fi
}
enabled() {
    local value
    value=$(networksetup -getnetworkserviceenabled "$service")
    case "$value" in Enabled|Disabled) echo "$value" ;; *) fail "service status [$value]" ;; esac
}
service_to() {
    if [[ $(enabled) != "$1" ]]; then
        local value=off
        if [[ $1 == Enabled ]]; then value=on; fi
        networksetup -setnetworkserviceenabled "$service" "$value"
        [[ $(enabled) == "$1" ]] || fail 'service update'
    fi
}
has_port() { [[ ",$1," == *",$2,"* ]]; }
config_to() {
    local wanted=$1 current reply dev cmd='d.add Interfaces *'
    current=$(configured) || fail 'cannot verify configured members'
    [[ $current != "$wanted" ]] || return 0
    # Preserve the original ordering and all other keys in the bridge dictionary.
    for dev in ${wanted//,/ }; do
        case "$dev" in -) ;; en2|en3|en4) cmd+=" $dev" ;; *) fail 'invalid saved port' ;; esac
    done
    reply=$(scutil --prefs <<< "get $pref
$cmd
set $pref
commit
apply
quit" 2>&1)
    [[ -z $reply ]] || fail "bridge configuration: $reply"
    [[ $(configured) == "$wanted" ]] || fail 'configured members differ'
}
live_to() {
    local wanted=$1 dev current
    for dev in "${ports[@]}"; do
        current=$(live) || fail 'cannot verify live members'
        if has_port "$wanted" "$dev"; then
            if ! has_port "$current" "$dev"; then ifconfig bridge0 addm "$dev"; fi
        elif has_port "$current" "$dev"; then
            ifconfig bridge0 deletem "$dev"
        fi
    done
}
tune() {
    local key=$1 value=$2
    if [[ $(sysctl -n "$key") != "$value" ]]; then sysctl -w "$key=$value"; fi
    [[ $(sysctl -n "$key") == "$value" ]] || fail "$key verification"
}
unplugged() {
    local dev status
    # Detached enX interfaces can be inactive while their TB buses have live peers.
    # Require a positive disconnected reading from all three audited physical buses.
    system_profiler SPThunderboltDataType | awk '
        /^[[:space:]]*Thunderbolt\/USB4 Bus [0-9]+:$/ { buses++ }
        /^[[:space:]]*Status:/ {
            states++
            if ($0 ~ /^[[:space:]]*Status: No device connected[[:space:]]*$/) empty++
        }
        END { exit !(buses == 3 && states == 3 && empty == 3) }
    ' || fail 'TB hardware connected or unreadable; unplug all TB cables'
    for dev in "${ports[@]}"; do
        status=$(ifconfig "$dev" | awk '$1=="status:" {print $2}')
        [[ $status == inactive ]] || fail "$dev status [$status]; unplug all TB cables"
    done
}
ready() {
    control
    [[ $(enabled) == Disabled && $(configured) == - && $(live) == - &&
       $(sysctl -n iogpu.wired_limit_mb) == 12800 &&
       $(sysctl -n net.inet.ip.forwarding) == 1 ]] || fail 'Phase 1 checks failed'
}

control
hw=$(networksetup -listallhardwareports | awk '/^Hardware Port:/ {p=substr($0,16)}
    /^Device:/ && (p=="Ethernet" || p ~ /^Thunderbolt [0-9]+$/) {print p "=" $2}')
[[ "$hw" == $'Ethernet=en0\nThunderbolt 1=en2\nThunderbolt 2=en3\nThunderbolt 4=en4' ]] || fail 'hardware mapping changed'
order=$(networksetup -listnetworkserviceorder)
[[ $order == *$'Thunderbolt Bridge\n(Hardware Port: Thunderbolt Bridge, Device: bridge0)'* ]] || fail 'service binding changed'
before_service=$(enabled)
before_config=$(configured)
before_live=$(live)
wired=$(sysctl -n iogpu.wired_limit_mb)
forward=$(sysctl -n net.inet.ip.forwarding)
[[ $wired =~ ^[0-9]+$ && $forward =~ ^[01]$ ]] || fail 'invalid sysctl readback'
case "$mode" in
    audit) echo "$ip service=$before_service configured=$before_config live=$before_live wired=$wired forwarding=$forward"; exit ;;
    check) ready; exit ;;
    unplugged) unplugged; exit ;;
    prep|rollback) [[ $EUID == 0 ]]; unplugged ;;
    *) fail 'unknown action' ;;
esac

umask 077
if [[ $mode == prep ]]; then
    mkdir -p "$state"
    if [[ ! -f $state/original ]]; then
        printf '%s\n' "$before_service $wired $forward $before_config $before_live" > "$state/pending"
        mv "$state/pending" "$state/original"
    fi
    service_to Disabled
    config_to -
    live_to -
    tune iogpu.wired_limit_mb 12800
    tune net.inet.ip.forwarding 1
    ready
else
    [[ -f $state/original ]] || { echo 'No pending Phase 1 changes'; exit 0; }
    read -r svc w f cfg runtime < "$state/original"
    [[ $svc =~ ^(Enabled|Disabled)$ && $w =~ ^[0-9]+$ && $f =~ ^[01]$ &&
       $cfg =~ ^-(,en[234])*$ && $runtime =~ ^-(,en[234])*$ ]] || fail 'invalid snapshot'
    config_to "$cfg"
    service_to "$svc"
    live_to "$runtime"
    tune iogpu.wired_limit_mb "$w"
    tune net.inet.ip.forwarding "$f"
    control
    [[ $(enabled) == "$svc" && $(configured) == "$cfg" ]] || fail 'rollback verification'
    restored=$(live)
    for dev in "${ports[@]}"; do
        if has_port "$runtime" "$dev"; then has_port "$restored" "$dev" || fail "$dev missing"
        elif has_port "$restored" "$dev"; then fail "unexpected $dev"; fi
    done
    rm "$state/original"
fi
