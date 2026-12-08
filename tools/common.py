"""Shared, restricted mathematical expression parser (not Python eval)."""
import ast
import operator
import sympy as sp

FUNCTIONS = {name: getattr(sp, name) for name in (
    'sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'sinh', 'cosh', 'Abs')}
CONSTANTS = {'pi': sp.pi, 'E': sp.E}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub,
             ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}


def symbols(names):
    """Create real-valued symbols from explicit, distinct variable names."""
    if not names or len(set(names)) != len(names):
        raise ValueError('Provide distinct variable names.')
    for name in names:
        if not isinstance(name, str) or not name.isidentifier() or name.startswith('_') or name in FUNCTIONS or name in CONSTANTS:
            raise ValueError(f'Invalid variable name: {name}')
    return {name: sp.Symbol(name, real=True) for name in names}


def parse(expression, env):
    """Allow only mathematical literals, declared symbols, operators and named functions.

    This is not a resource sandbox: do not execute arbitrary model-generated inputs.
    Use explicit multiplication, e.g. 2*x, and ** (or ^) for powers.
    """
    if not isinstance(expression, str) or len(expression) > 2000:
        raise ValueError('Expected a short mathematical expression.')
    tree = ast.parse(expression.replace('^', '**'), mode='eval')

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in CONSTANTS:
                return CONSTANTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            return FUNCTIONS[node.func.id](*(visit(a) for a in node.args))
        raise ValueError('Unsupported mathematical expression.')

    return visit(tree.body)


def number(value):
    """Preserve exact rational values for numeric input."""
    # --- FIX: Convert strings to numbers if the LLM sends them as strings ---
    if isinstance(value, str):
        try:
            value = float(value)
            if value.is_integer():
                value = int(value)
        except ValueError:
            pass  # If it's not a number, let it fall through to the error below
    # ------------------------------------------------------------------------

    if type(value) not in (int, float):
        raise ValueError('Expected a real number.')
    return sp.Rational(str(value))


def matrix(rows):
    """Convert a numeric rectangular list into an exact SymPy matrix."""
    # --- FIX: If the LLM sends the matrix as a string, parse it into a list ---
    if isinstance(rows, str):
        try:
            rows = ast.literal_eval(rows)
        except (ValueError, SyntaxError):
            raise ValueError('Expected a valid matrix structure.')
    # -------------------------------------------------------------------------

    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('Expected a nonempty rectangular matrix.')
    return sp.Matrix([[number(v) for v in row] for row in rows])