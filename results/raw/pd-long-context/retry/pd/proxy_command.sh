#!/usr/bin/env bash
exec python3 -u /data/MetaX-InferLab/scripts/mooncake_connector_proxy.py --prefill http://127.0.0.1:8010 8998 --decode http://127.0.0.1:8020 --host 127.0.0.1 --port 8030 
