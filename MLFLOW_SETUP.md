# MLflow Setup for LLM Observability

This guide explains how to set up and view MLflow traces and sessions for LLM calls.

## Prerequisites

1. Install MLflow 2.8.0 or higher:
   ```bash
   pip install mlflow>=2.8.0
   ```

2. Ensure MLflow is enabled in your `.env` file:
   ```env
   MLFLOW_ENABLED=true
   MLFLOW_EXPERIMENT_NAME=ai_banking_llm_calls
   # Optional: Set custom tracking URI
   # MLFLOW_TRACKING_URI=http://localhost:5000
   ```

## Starting MLflow UI

To view traces and sessions, start the MLflow UI:

```bash
# Using local file store (default)
mlflow ui

# Or with custom tracking URI
mlflow ui --backend-store-uri ./mlruns

# Or connect to MLflow server
mlflow ui --backend-store-uri http://localhost:5000
```

The UI will be available at `http://localhost:5000`

## Viewing Traces

1. **Open MLflow UI**: Navigate to `http://localhost:5000`
2. **Select Experiment**: Choose "ai_banking_llm_calls" from the experiments list
3. **View Traces Tab**: Click on the "Traces" tab in the UI
4. **Filter by Session**: Use the filter `tag.session_id = '<conversation_id>'` to view all traces for a specific conversation

## Viewing Sessions

Sessions group related traces together. To view sessions:

1. **Open MLflow UI**: Navigate to `http://localhost:5000`
2. **Select Experiment**: Choose "ai_banking_llm_calls"
3. **View Sessions Tab**: Click on the "Sessions" tab (if available in your MLflow version)
4. **Filter by Session ID**: Use `tag.session_id = '<conversation_id>'` to filter

## What Gets Tracked

- **Traces**: Each LLM call creates a trace with:
  - Input prompts
  - Output responses
  - Latency metrics
  - Token counts (if available)
  - Tool calls
  - Agent runs

- **Sessions**: Traces are grouped by `conversation_id` (used as `session_id` tag) to show:
  - All LLM calls in a conversation
  - Conversation flow
  - Tool call sequences

## Troubleshooting

### Traces not showing up

1. **Check MLflow is initialized**: Look for log messages like "MLflow tracking initialized successfully"
2. **Verify experiment exists**: Check that the experiment "ai_banking_llm_calls" exists
3. **Check MLflow version**: Ensure you have MLflow 2.8.0+ installed
4. **Verify tracking URI**: Make sure the MLflow UI is pointing to the same tracking URI as your app

### Sessions not grouping

1. **Check session_id tags**: Ensure `conversation_id` is being passed to tracking functions
2. **Verify tags are set**: Check MLflow UI to see if `session_id` tags are present on traces
3. **MLflow version**: Sessions view requires MLflow 2.8.0+ with tracing support

### Viewing in MLflow UI

If you don't see a "Traces" or "Sessions" tab:
- Update MLflow to the latest version: `pip install --upgrade mlflow`
- Restart the MLflow UI
- Check that traces are being created (look in the Runs tab for nested runs)

## Programmatic Access

You can also query traces programmatically:

```python
import mlflow

# Search for traces with a specific session_id
traces = mlflow.search_traces(filter_string="tag.session_id = '<conversation_id>'")

# Get all traces in an experiment
traces = mlflow.search_traces(experiment_ids=["<experiment_id>"])
```
