set -euo pipefail

BASE="/user/$(whoami)/fake_streaming"

echo "Resetting HDFS directory $BASE ..."
hdfs dfs -rm -r -f -skipTrash "$BASE" 2>/dev/null || true

echo "Creating directory tree ..."
hdfs dfs -mkdir -p \
    "$BASE/input" \
    "$BASE/streaming_input" \
    "$BASE/processed" \
    "$BASE/duplicates" \
    "$BASE/checksums" \
    "$BASE/model" \
    "$BASE/metrics"

echo "Uploading original CSV (reference copy) ..."
hdfs dfs -put -f data/creditcard.csv "$BASE/input/"

echo "Uploading chunks ..."
hdfs dfs -put -f data/chunks/*.csv "$BASE/streaming_input/"

echo ""
echo "HDFS layout:"
hdfs dfs -ls -R "$BASE" | awk '{print "  " $NF}'

echo ""
echo "Streaming input ready: $(hdfs dfs -ls "$BASE/streaming_input/" | grep -c '\.csv$') chunk(s)"
