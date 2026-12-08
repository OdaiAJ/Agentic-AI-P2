import ollama
import sympy as sp
import ast
import operator

# ==========================================
# FIXED COMMON.PY HELPERS
# ==========================================
FUNCTIONS = {name: getattr(sp, name) for name in (
    'sin', 'cos', 'tan', 'exp', 'log', 'sqrt', 'sinh', 'cosh', 'Abs')}
CONSTANTS = {'pi': sp.pi, 'E': sp.E}
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub,
             ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow}


def symbols(names):
    if not names or len(set(names)) != len(names):
        raise ValueError('Provide distinct variable names.')
    return {name: sp.Symbol(name, real=True) for name in names}


def parse(expression, env):
    if not isinstance(expression, str) or len(expression) > 2000:
        raise ValueError('Expected a short mathematical expression.')
    tree = ast.parse(expression.replace('^', '**'), mode='eval')

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Rational(str(node.value))
        if isinstance(node, ast.Name):
            if node.id in env: return env[node.id]
            if node.id in CONSTANTS: return CONSTANTS[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call) and isinstance(node.func,
                                                     ast.Name) and node.func.id in FUNCTIONS and not node.keywords:
            return FUNCTIONS[node.func.id](*(visit(a) for a in node.args))
        raise ValueError('Unsupported mathematical expression.')

    return visit(tree.body)


def number(value):
    if isinstance(value, str):
        try:
            value = float(value)
            if value.is_integer(): value = int(value)
        except ValueError:
            pass
    if type(value) not in (int, float):
        raise ValueError(f'Expected a real number. Got {type(value)}.')
    return sp.Rational(str(value))


def matrix(rows):
    if isinstance(rows, str):
        try:
            rows = ast.literal_eval(rows)
        except (ValueError, SyntaxError):
            raise ValueError('Expected a valid matrix structure.')
    if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('Expected a nonempty rectangular matrix.')
    return sp.Matrix([[number(v) for v in row] for row in rows])


def _univariate(expression, variable):
    env = symbols([variable])
    return parse(expression, env), env[variable]


# ==========================================
# THE UNDERLYING MATH FUNCTIONS
# ==========================================
# Category A
def add(a, b): return number(a) + number(b)


def subtract(a, b): return number(a) - number(b)


def multiply(a, b): return number(a) * number(b)


def divide(a, b):
    if number(b) == 0: raise ValueError('Division by zero.')
    return number(a) / number(b)


def power(a, b): return number(a) ** number(b)


def nth_root(number_value, degree): return sp.real_root(number(number_value), int(degree))


def logarithm(number_value, base): return sp.log(number(number_value), number(base))


def exponential(number_value): return sp.exp(number(number_value))


def sine(angle): return sp.sin(number(angle))


def cosine(angle): return sp.cos(number(angle))


# Category B
def derivative(expression, variable):
    f, x = _univariate(expression, variable);
    return sp.diff(f, x)


def higher_order_derivative(expression, variable, order):
    f, x = _univariate(expression, variable);
    return sp.diff(f, x, int(order))


def partial_derivative(expression, variables, variable):
    env = symbols([v.strip() for v in variables.split(',')]);
    return sp.diff(parse(expression, env), env[variable])


def indefinite_integral(expression, variable):
    f, x = _univariate(expression, variable);
    return sp.integrate(f, x)


def definite_integral(expression, variable, lower, upper):
    f, x = _univariate(expression, variable);
    return sp.integrate(f, (x, number(lower), number(upper)))


def limit(expression, variable, point, side):
    f, x = _univariate(expression, variable)
    return sp.limit(f, x, number(point), dir={'left': '-', 'right': '+', 'both': '+-'}[side])


def solve_equation(expression, variable):
    f, x = _univariate(expression, variable);
    return sp.solveset(f, x, domain=sp.S.Reals)


def numerical_root(expression, variable, guess):
    f, x = _univariate(expression, variable);
    return sp.nsolve(f, x, number(guess))


def solve_ode(rhs, variable, dependent):
    env = symbols([variable, dependent])
    x, y = env[variable], env[dependent]
    yx = sp.Function(dependent)(x)
    return sp.dsolve(sp.Eq(sp.diff(yx, x), parse(rhs, env).subs(y, yx)), yx)


def taylor_series(expression, variable, point, degree):
    f, x = _univariate(expression, variable);
    return sp.series(f, x, number(point), int(degree) + 1).removeO()


# Category C
def matrix_multiply(matrix_a, matrix_b): return matrix(matrix_a) * matrix(matrix_b)


def matrix_inverse(matrix_a): return matrix(matrix_a).inv()


def matrix_transpose(matrix_a): return matrix(matrix_a).T


def determinant(matrix_a): return matrix(matrix_a).det()


def matrix_rank(matrix_a): return matrix(matrix_a).rank()


def eigenvalues(matrix_a): return matrix(matrix_a).eigenvals()


def eigenvectors(matrix_a): return [basis for _, _, basis in matrix(matrix_a).eigenvects()]


def linear_system(matrix_a, vector_b): return sp.linsolve(
    (matrix(matrix_a), sp.Matrix([number(v) for v in ast.literal_eval(vector_b)])))


def jacobian(expressions, variables):
    env = symbols([v.strip() for v in variables.split(',')])
    return sp.Matrix([parse(f, env) for f in expressions.split(',')]).jacobian(list(env.values()))


def hessian(expression, variables):
    env = symbols([v.strip() for v in variables.split(',')])
    return sp.hessian(parse(expression, env), list(env.values()))


# ==========================================
# THE 10-IN-3 TOOLS (Medium Granularity)
# ==========================================

def basic_math(action: str, param1: str = "", param2: str = "") -> str:
    """Performs basic arithmetic and scientific math.
    Valid actions: add, subtract, multiply, divide, power, nth_root, logarithm, exponential, sine, cosine.
    Use param1 for the first number/angle. Use param2 for the second number/base."""
    try:
        p1, p2 = param1, param2
        if action == "add":
            return str(add(p1, p2))
        elif action == "subtract":
            return str(subtract(p1, p2))
        elif action == "multiply":
            return str(multiply(p1, p2))
        elif action == "divide":
            return str(divide(p1, p2))
        elif action == "power":
            return str(power(p1, p2))
        elif action == "nth_root":
            return str(nth_root(p1, p2))
        elif action == "logarithm":
            return str(logarithm(p1, p2))
        elif action == "exponential":
            return str(exponential(p1))
        elif action == "sine":
            return str(sine(p1))
        elif action == "cosine":
            return str(cosine(p1))
        else:
            return f"Error: Unknown action '{action}' in basic_math."
    except Exception as e:
        return f"Error: {str(e)}"


def calculus(action: str, param1: str = "", param2: str = "", param3: str = "", param4: str = "") -> str:
    """Performs symbolic calculus and equation solving.
    Valid actions: derivative, higher_order_derivative, partial_derivative, indefinite_integral, definite_integral, limit, solve_equation, numerical_root, solve_ode, taylor_series.
    param1 = expression, param2 = variable(s), param3 = order/point/lower bound, param4 = upper bound/side."""
    try:
        p1, p2, p3, p4 = param1, param2, param3, param4
        if action == "derivative":
            return str(derivative(p1, p2))
        elif action == "higher_order_derivative":
            return str(higher_order_derivative(p1, p2, p3))
        elif action == "partial_derivative":
            return str(partial_derivative(p1, p2, p3))
        elif action == "indefinite_integral":
            return str(indefinite_integral(p1, p2))
        elif action == "definite_integral":
            return str(definite_integral(p1, p2, p3, p4))
        elif action == "limit":
            return str(limit(p1, p2, p3, p4))
        elif action == "solve_equation":
            return str(solve_equation(p1, p2))
        elif action == "numerical_root":
            return str(numerical_root(p1, p2, p3))
        elif action == "solve_ode":
            return str(solve_ode(p1, p2, p3))
        elif action == "taylor_series":
            return str(taylor_series(p1, p2, p3, p4))
        else:
            return f"Error: Unknown action '{action}' in calculus."
    except Exception as e:
        return f"Error: {str(e)}"


def linear_algebra(action: str, param1: str = "", param2: str = "") -> str:
    """Performs matrix and linear algebra operations.
    Valid actions: matrix_multiply, matrix_inverse, matrix_transpose, determinant, matrix_rank, eigenvalues, eigenvectors, linear_system, jacobian, hessian.
    param1 = matrix A or expression(s). param2 = matrix B, vector b, or variables."""
    try:
        p1, p2 = param1, param2
        if action == "matrix_multiply":
            return str(matrix_multiply(p1, p2))
        elif action == "matrix_inverse":
            return str(matrix_inverse(p1))
        elif action == "matrix_transpose":
            return str(matrix_transpose(p1))
        elif action == "determinant":
            return str(determinant(p1))
        elif action == "matrix_rank":
            return str(matrix_rank(p1))
        elif action == "eigenvalues":
            return str(eigenvalues(p1))
        elif action == "eigenvectors":
            return str(eigenvectors(p1))
        elif action == "linear_system":
            return str(linear_system(p1, p2))
        elif action == "jacobian":
            return str(jacobian(p1, p2))
        elif action == "hessian":
            return str(hessian(p1, p2))
        else:
            return f"Error: Unknown action '{action}' in linear_algebra."
    except Exception as e:
        return f"Error: {str(e)}"




