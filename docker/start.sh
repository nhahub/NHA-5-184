#!/usr/bin/env bash
# Starts the API and the web page inside the container. If either one stops, the container stops too,
# so Docker or Azure restarts it instead of showing a page with no API behind it.
#
#   PORT          port of the web page (default 8501)
#   RG_API_HOST   where the API listens (default 127.0.0.1 = reachable only inside the container;
#                 set 0.0.0.0 only for local testing with -p 127.0.0.1:8000:8000)
set -uo pipefail

uvicorn Backend_API.API:app --host "${RG_API_HOST:-127.0.0.1}" --port 8000 --no-server-header &
api=$!

streamlit run Streamlit_App/streamlit_app.py --server.port "${PORT:-8501}" &
page=$!

trap 'kill -TERM "$api" "$page" 2>/dev/null' TERM INT

wait -n "$api" "$page"
status=$?
echo "start.sh: a service stopped (exit $status), stopping the container" >&2
kill -TERM "$api" "$page" 2>/dev/null
wait
exit "$status"
