#!/bin/bash
# Run deploy.run on the drone so that losing SSH or WiFi doesn't stop it.
#   deploy/flight.sh start --dry-run --engage-now      (or: start --send)
#   deploy/flight.sh watch | status | stop             (stop only after landing)
# Leaving `watch` with Ctrl+C doesn't stop the controller.
cd "$(dirname "$0")/.." || exit 1
PIDF=runs/flight.pid; OUT=runs/flight.txt
mkdir -p runs
running() { [ -f $PIDF ] && grep -qa flight_main "/proc/$(cat $PIDF)/cmdline" 2>/dev/null; }
case "$1" in
  start) shift
    if running; then echo "already running (pid $(cat $PIDF)): stop it first"; exit 1; fi
    # A background job ignores Ctrl+C's signal, so restore it: `stop` then closes the logs.
    setsid python3 -u -c 'import signal, sys  # flight_main
signal.signal(signal.SIGINT, signal.default_int_handler)
from deploy.run import main
sys.exit(main(["run", "--config", "deploy/cage.json"] + sys.argv[1:]))' "$@" > $OUT 2>&1 < /dev/null &
    echo $! > $PIDF
    sleep 4
    if running; then echo "started (pid $(cat $PIDF))"; else echo "FAILED TO START:"; cat $OUT; exit 1; fi ;;
  watch) tail -n 40 -f $OUT ;;
  status) if running; then echo "running (pid $(cat $PIDF))"; else echo "not running"; fi; tail -n 1 $OUT ;;
  stop) if running; then kill -INT "$(cat $PIDF)"; sleep 2; fi
    if running; then echo "STILL RUNNING"; exit 1; fi; echo "stopped"; tail -n 3 $OUT ;;
  *) echo "usage: $0 start [run options] | watch | status | stop"; exit 2 ;;
esac
