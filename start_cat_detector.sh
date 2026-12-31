#!/bin/bash

cd /home/a0547qwu9

echo "================================"
echo "       CAT DETECTOR START"
echo "================================"

source /home/a0547qwu9/cat_detector_env/bin/activate

echo "Starting cat detection..."

python -u /home/a0547qwu9/cat_detector.py

echo ""
echo "================================"
echo "Cat detector has stopped."
echo "Check any error messages above."
echo "================================"

read -p "Press ENTER to close this window..."
