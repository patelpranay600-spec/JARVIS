import ast
import math
import operator
import subprocess
import sys
import tempfile
from pathlib import Path
from fastmcp import FastMCP

mcp = FastMCP("Jarvis-Sandbox")

SANDBOX_DIR = Path.home() / "jarvis_sandbox"
SANDBOX_DIR.mkdir(parents=True, exist_ok=True)
MAX_OUTPUT_CHARS = 3000

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "factorial": math.factorial,
    "gcd": math.gcd,
    "pi": math.pi,
    "e": math.e,
}


def _eval_node(node: ast.AST):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_FUNCS:
        val = _SAFE_FUNCS[node.id]
        if isinstance(val, (int, float)):
            return val
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large.")
        return _SAFE_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if callable(fn):
            args = [_eval_node(a) for a in node.args]
            return fn(*args)
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


@mcp.tool()
def python_eval_math(expression: str) -> str:
    """[TIER 0] Safely evaluate a mathematical expression (supports +, -, *, /, **, sqrt, log, sin, cos, pi, e)."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _eval_node(tree.body)
        return str(result)
    except Exception as exc:
        return f"Math evaluation error: {exc}"


@mcp.tool()
def run_python(code: str, timeout: int = 15) -> str:
    """[TIER 1 - REQUIRES APPROVAL] Execute a Python script in an isolated sandbox directory and return stdout/stderr."""
    clamped_timeout = max(1, min(timeout, 30))
    script_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            dir=SANDBOX_DIR,
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(code)
            script_path = Path(tmp.name)

        proc = subprocess.run(
            [sys.executable, "-I", str(script_path)],
            cwd=str(SANDBOX_DIR),
            capture_output=True,
            text=True,
            timeout=clamped_timeout,
        )
        output = ""
        if proc.stdout:
            output += proc.stdout
        if proc.stderr:
            output += ("\n[STDERR]\n" if output else "[STDERR]\n") + proc.stderr
        output = output.strip() or f"(Exited with code {proc.returncode}, no output)"

        if len(output) > MAX_OUTPUT_CHARS:
            output = output[:MAX_OUTPUT_CHARS] + "\n\n...[TRUNCATED]"
        return output
    except subprocess.TimeoutExpired:
        return f"Execution timed out after {clamped_timeout}s."
    except Exception as exc:
        return f"Sandbox execution error: {exc}"
    finally:
        if script_path and script_path.exists():
            script_path.unlink(missing_ok=True)


if __name__ == "__main__":
    mcp.run(transport="http", host="127.0.0.1", port=8009)