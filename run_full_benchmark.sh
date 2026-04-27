#!/bin/bash

# Configuration
CHUNK_SIZE=500
TOTAL_SAMPLES=6839
RUN_NAME="run_full_benchmarks"

echo "=== Arabic ASR/AST Full Benchmark Orchestrator ==="
echo "Total Samples: $TOTAL_SAMPLES"
echo "Chunk Size:    $CHUNK_SIZE"
echo "Run Name:      $RUN_NAME"
echo "--------------------------------------------------"

# Calculate number of chunks
NUM_CHUNKS=$(( (TOTAL_SAMPLES + CHUNK_SIZE - 1) / CHUNK_SIZE ))

for (( i=0; i<$NUM_CHUNKS; i++ ))
do
    START=$(( i * CHUNK_SIZE ))
    END=$(( (i + 1) * CHUNK_SIZE ))
    if [ $END -gt $TOTAL_SAMPLES ]; then
        END=$TOTAL_SAMPLES
    fi
    
    CHUNK_ID=$(printf "chunk_%04d" $((i + 1)))
    
    echo ""
    echo "[$(date +'%Y-%m-%d %H:%M:%S')] Starting $CHUNK_ID ($START to $END)..."
    
    python benchmark_runner.py \
        --chunk-id "$CHUNK_ID" \
        --start "$START" \
        --end "$END" \
        --run_name "$RUN_NAME" \
        --resume
    
    if [ $? -ne 0 ]; then
        echo "Error: $CHUNK_ID failed. Stopping."
        exit 1
    fi
done

echo ""
echo "=== All chunks completed. Starting aggregation... ==="
python aggregate_results.py

echo "=== Full Benchmark Execution Finished Successfully ==="
