#!/bin/python3

import math
import os
import random
import re
import sys

#
# Complete the 'obfuscateCardMetadata' function below.
#
# The function is expected to return a STRING_ARRAY.
# The function accepts following parameters:
#  1. INTEGER card_bin
#  2. STRING_ARRAY card_intervals
#

def obfuscateCardMetadata(card_bin, card_intervals):
    # 1. Setup Prefix and Global Bounds
    prefix_str = str(card_bin)
    GLOBAL_MIN = int(prefix_str + "0000000000")
    GLOBAL_MAX = int(prefix_str + "9999999999")

    parsed_intervals = []

    # 2. Parse Inputs
    for item in card_intervals:
        parts = item.split(',')
        full_start = int(prefix_str + parts[0])
        full_end = int(prefix_str + parts[1])
        brand = parts[2]
        
        parsed_intervals.append({
            'start': full_start,
            'end': full_end,
            'brand': brand
        })

    # 3. Sort: Start ASC, End DESC
    # sorting by end desc ensures that if two intervals start at the same time, 
    # the larger one comes first, so it correctly "covers" the smaller one.
    parsed_intervals.sort(key=lambda x: (x['start'], -x['end']))

    outer_intervals = []
    inner_intervals = []
    
    # Track the end of the current 'covering' interval
    current_covering_end = -1

    # 4. Separate Outer (Covering) vs Inner (Subset)
    for interval in parsed_intervals:
        # If interval ends inside the current covering range, it's a subset
        if interval['end'] <= current_covering_end:
            inner_intervals.append(interval)
        else:
            # It extends past the previous, so it's a new Outer interval
            outer_intervals.append(interval)
            current_covering_end = interval['end']

    if not outer_intervals:
        return []

    # 5. Extend ONLY the Outer Intervals (Part 1 & 2)
    
    # Extend first start to Global Min
    if outer_intervals[0]['start'] > GLOBAL_MIN:
        outer_intervals[0]['start'] = GLOBAL_MIN
        
    # Fill Gaps between Outer intervals
    for i in range(len(outer_intervals) - 1):
        current = outer_intervals[i]
        next_interval = outer_intervals[i+1]
        
        # Extend current end to touch the start of next
        if current['end'] < next_interval['start'] - 1:
            current['end'] = next_interval['start'] - 1
            
    # Extend last end to Global Max
    if outer_intervals[-1]['end'] < GLOBAL_MAX:
        outer_intervals[-1]['end'] = GLOBAL_MAX

    # 6. Combine and Re-sort
    all_intervals = outer_intervals + inner_intervals
    all_intervals.sort(key=lambda x: (x['start'], -x['end']))

    # 7. Merge Adjacent Intervals with Same Brand (Part 4)
    merged = []
    for current in all_intervals:
        if not merged:
            merged.append(current)
        else:
            prev = merged[-1]
            
            # Check adjacency and brand
            is_adjacent = (prev['end'] + 1 == current['start'])
            same_brand = (prev['brand'] == current['brand'])
            
            if is_adjacent and same_brand:
                prev['end'] = current['end']
            else:
                merged.append(current)

    # 8. Format Output
    result = []
    for item in merged:
        result.append(f"{item['start']},{item['end']},{item['brand']}")
        
    return result

if __name__ == '__main__':
    # Driver code from the environment
    try:
        fptr = open(os.environ['OUTPUT_PATH'], 'w')
    except KeyError:
        fptr = sys.stdout

    try:
        line1 = input().strip()
        if not line1: sys.exit(0)
        card_bin = int(line1)

        line2 = input().strip()
        if not line2: sys.exit(0)
        card_intervals_count = int(line2)

        card_intervals = []

        for _ in range(card_intervals_count):
            card_intervals_item = input()
            card_intervals.append(card_intervals_item)

        result = obfuscateCardMetadata(card_bin, card_intervals)

        fptr.write('\n'.join(result))
        fptr.write('\n')

        if fptr is not sys.stdout:
            fptr.close()
    except EOFError:
        pass