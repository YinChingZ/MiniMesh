#!/bin/bash
# Run on mini01. sudo prompts belong to the operator's terminal.
set -euo pipefail
cd "$(dirname "$0")"
action=${1:-prep}
case "$action" in
    prep|rollback|--audit|--check) ;;
    *) echo "Usage: $0 [--audit|--check]" >&2; exit 2 ;;
esac
ctrl_prefix=${MINIMESH_CTRL_SUBNET_PREFIX:-192.0.2.10}
source_ip=${MINIMESH_CTRL_SOURCE_IP:-${ctrl_prefix}1}
ssh_user=${MINIMESH_SSH_USER:-$USER}
[[ $(hostname -s) == mini01 && $(/usr/sbin/ipconfig getifaddr en0) == "$source_ip" ]]
# bash and the fleet's zsh login shell both support printf %q quoting.
printf -v worker '%q' "$(cat node_step1.sh)"
ssh_options=(-F /dev/null -b "$source_ip" -o BatchMode=yes -o StrictHostKeyChecking=yes
             -o ConnectTimeout=8 -o ForwardAgent=no -o ClearAllForwardings=yes)

fleet() {
    local mode=$1 n ip iface prefix tty
    for n in 1 2 3 4 5 6 7; do
        ip="${ctrl_prefix}${n}"
        iface=$(/sbin/route -n get "$ip" | awk '/interface:/ {print $2}')
        [[ "$iface" == en0 || ( "$n" == 1 && "$iface" == lo0 ) ]] || {
            echo "STOP: unexpected route to $ip via $iface" >&2; exit 1;
        }
        prefix=''
        tty=-T
        if [[ $mode == prep || $mode == rollback ]]; then
            [[ -t 0 ]] || { echo "Run from an interactive terminal." >&2; exit 1; }
            prefix='/usr/bin/sudo /usr/bin/lockf -t 0 /var/run/minimesh-gate8a.lock'
            tty=-tt
        fi
        echo "mini0$n $mode"
        /usr/bin/ssh "${ssh_options[@]}" "$tty" "${ssh_user}@$ip" \
            "$prefix /bin/bash -c $worker gate8a $mode $n $ctrl_prefix"
    done
}
case "$action" in
    --audit) fleet audit ;;
    --check) fleet check; echo 'CHECK OK 7/7' ;;
    prep) fleet unplugged; fleet prep; fleet check; echo 'PREP OK 7/7' ;;
    rollback) fleet unplugged; fleet rollback; echo 'ROLLBACK OK 7/7' ;;
esac
