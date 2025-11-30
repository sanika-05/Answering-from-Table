#!/bin/sh

if [ "$1" = "test" ]; then
    python3 trial.py "$1" "$2" "$3"
else
    python3 train.py "$1" "$2"
fi
