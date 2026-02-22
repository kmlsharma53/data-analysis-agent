import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# Stateful: holds the loaded DataFrame for the session
_df: pd.DataFrame | None = None
_data_dir: Path = Path(__file__).resolve().parent / "data"

# ---------------------------------------------------------------------------
# Tool definitions (Anthropic tool-use schema)
# ---------------------------------------------------------------------------

TOOLS_SCHEMA = [
    {
        "name": "load_dataset",
        "description": "Load a CSV file into memory. Returns the column names, data types, shape, and first 5 rows.",
        "input_schema": {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "CSV filename inside the data/ directory (e.g. 'sales.csv')",
                }
            },
            "required": ["filename"],
        },
    },
    {
        "name": "describe_data",
        "description": "Return summary statistics (count, mean, std, min, max, quartiles) for all numeric columns in the loaded dataset.",
        "input_schema": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "filter_data",
        "description": "Filter rows where a column meets a condition. Supports operators: ==, !=, >, <, >=, <=, contains. Returns matching rows (max 20).",
        "input_schema": {
            "type": "object",
            "properties": {
                "column": {"type": "string", "description": "Column name to filter on"},
                "operator": {
                    "type": "string",
                    "enum": ["==", "!=", ">", "<", ">=", "<=", "contains"],
                    "description": "Comparison operator",
                },
                "value": {
                    "type": "string",
                    "description": "Value to compare against (will be cast to the column's dtype)",
                },
            },
            "required": ["column", "operator", "value"],
        },
    },
    {
        "name": "correlate_columns",
        "description": "Compute the Pearson correlation coefficient between two numeric columns.",
        "input_schema": {
            "type": "object",
            "properties": {
                "column_a": {"type": "string", "description": "First numeric column"},
                "column_b": {"type": "string", "description": "Second numeric column"},
            },
            "required": ["column_a", "column_b"],
        },
    },
    {
        "name": "plot_chart",
        "description": "Generate a chart from the loaded dataset and save it as a PNG file. Supported types: bar, line, scatter, histogram.",
        "input_schema": {
            "type": "object",
            "properties": {
                "chart_type": {
                    "type": "string",
                    "enum": ["bar", "line", "scatter", "histogram"],
                    "description": "Type of chart to generate",
                },
                "x_column": {
                    "type": "string",
                    "description": "Column for the x-axis (not needed for histogram)",
                },
                "y_column": {
                    "type": "string",
                    "description": "Column for the y-axis (or the value column for histogram)",
                },
                "group_by": {
                    "type": "string",
                    "description": "Optional: column to group/aggregate by before plotting",
                },
                "title": {
                    "type": "string",
                    "description": "Chart title",
                },
            },
            "required": ["chart_type", "y_column", "title"],
        },
    },
]

# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def _load_dataset(filename: str) -> str:
    global _df
    path = _data_dir / filename
    if not path.exists():
        available = [f.name for f in _data_dir.glob("*.csv")]
        return f"Error: '{filename}' not found. Available files: {available}"
    _df = pd.read_csv(path)
    dtypes = "\n".join(f"  {col}: {dtype}" for col, dtype in _df.dtypes.items())
    preview = _df.head().to_string(index=False)
    return (
        f"Loaded '{filename}': {_df.shape[0]} rows x {_df.shape[1]} columns\n\n"
        f"Columns & types:\n{dtypes}\n\n"
        f"First 5 rows:\n{preview}"
    )


def _describe_data() -> str:
    if _df is None:
        return "Error: No dataset loaded. Use load_dataset first."
    return _df.describe(include="all").to_string()


def _filter_data(column: str, operator: str, value: str) -> str:
    if _df is None:
        return "Error: No dataset loaded. Use load_dataset first."
    if column not in _df.columns:
        return f"Error: Column '{column}' not found. Available: {list(_df.columns)}"

    col = _df[column]

    # Cast value to match column dtype
    if pd.api.types.is_numeric_dtype(col):
        cast_value = float(value)
    else:
        cast_value = value

    ops = {
        "==": lambda c, v: c == v,
        "!=": lambda c, v: c != v,
        ">": lambda c, v: c > v,
        "<": lambda c, v: c < v,
        ">=": lambda c, v: c >= v,
        "<=": lambda c, v: c <= v,
        "contains": lambda c, v: c.astype(str).str.contains(str(v), case=False, na=False),
    }

    mask = ops[operator](col, cast_value)
    result = _df[mask]
    total = len(result)
    preview = result.head(20).to_string(index=False)
    return f"Found {total} matching rows (showing up to 20):\n{preview}"


def _correlate_columns(column_a: str, column_b: str) -> str:
    if _df is None:
        return "Error: No dataset loaded. Use load_dataset first."
    for col_name in (column_a, column_b):
        if col_name not in _df.columns:
            return f"Error: Column '{col_name}' not found. Available: {list(_df.columns)}"
        if not pd.api.types.is_numeric_dtype(_df[col_name]):
            return f"Error: Column '{col_name}' is not numeric."

    corr = _df[column_a].corr(_df[column_b])
    return (
        f"Pearson correlation between '{column_a}' and '{column_b}': {corr:.4f}\n"
        f"Interpretation: {'Strong' if abs(corr) > 0.7 else 'Moderate' if abs(corr) > 0.4 else 'Weak'} "
        f"{'positive' if corr > 0 else 'negative'} correlation."
    )


def _plot_chart(chart_type: str, y_column: str, title: str, x_column: str | None = None, group_by: str | None = None) -> str:
    if _df is None:
        return "Error: No dataset loaded. Use load_dataset first."

    fig, ax = plt.subplots(figsize=(10, 6))

    try:
        if group_by:
            plot_df = _df.groupby(group_by)[y_column].sum().reset_index()
            x_data = plot_df[group_by]
            y_data = plot_df[y_column]
        else:
            plot_df = _df
            x_data = plot_df[x_column] if x_column else None
            y_data = plot_df[y_column]

        if chart_type == "bar":
            ax.bar(x_data.astype(str), y_data)
            ax.set_xlabel(group_by or x_column or "")
        elif chart_type == "line":
            ax.plot(x_data, y_data, marker="o")
            ax.set_xlabel(x_column or group_by or "")
        elif chart_type == "scatter":
            ax.scatter(x_data, y_data, alpha=0.6)
            ax.set_xlabel(x_column or "")
        elif chart_type == "histogram":
            ax.hist(y_data.dropna(), bins=15, edgecolor="black")
            ax.set_xlabel(y_column)
            ax.set_ylabel("Frequency")

        ax.set_title(title)
        ax.set_ylabel(y_column if chart_type != "histogram" else "Frequency")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()

        output_path = _data_dir / "chart.png"
        fig.savefig(output_path, dpi=100)
        plt.close(fig)
        return f"Chart saved to: {output_path}"

    except Exception as e:
        plt.close(fig)
        return f"Error generating chart: {e}"


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def execute_tool(name: str, tool_input: dict) -> str:
    dispatch = {
        "load_dataset": lambda: _load_dataset(**tool_input),
        "describe_data": lambda: _describe_data(),
        "filter_data": lambda: _filter_data(**tool_input),
        "correlate_columns": lambda: _correlate_columns(**tool_input),
        "plot_chart": lambda: _plot_chart(**tool_input),
    }
    fn = dispatch.get(name)
    if fn is None:
        return f"Error: Unknown tool '{name}'"
    try:
        return fn()
    except Exception as e:
        return f"Error executing {name}: {e}"
