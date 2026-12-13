#!/bin/bash
# slot worker: pops the first line of src/queue.txt (under flock) and runs it; idles when the queue is empty; exits if src/queue.stop exists and queue is empty
cd work/fresh5_1118
while true; do
  job=$(flock src/queue.lock bash -c 'head -n 1 src/queue.txt 2>/dev/null; sed -i 1d src/queue.txt 2>/dev/null')
  if [ -z "$job" ]; then [ -f src/queue.stop ] && exit 0; sleep 10; continue; fi
  echo "$(date +%T) start: ${job:0:140}" >> logs/runner.log
  bash -c "$job"
  echo "$(date +%T) done:  ${job:0:60}" >> logs/runner.log
done
