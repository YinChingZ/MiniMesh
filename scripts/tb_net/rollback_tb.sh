#!/bin/bash
# Roll back Phase 1. Physically unplug all seven TB cables first.
set -eu
exec /bin/bash "$(dirname "$0")/step1_prep_nodes.sh" rollback
