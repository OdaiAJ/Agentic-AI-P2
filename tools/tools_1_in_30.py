import ollama
"""Category A: ten basic and scientific calculator operations."""
import sympy as sp
from tools.common import symbols, parse, number, matrix


def add(a, b):
    """Add two numbers."""
    return number(a) + number(b)


def subtract(a, b):
    """Subtract b from a."""
    return number(a) - number(b)


def multiply(a, b):
    """Multiply two numbers."""
    return number(a) * number(b)


def divide(a, b):
    """Divide a by nonzero b."""
    if b == 0:
        raise ValueError('Division by zero.')
    return number(a) / number(b)


def power(a, b):
    """Raise a to the power b."""
    return number(a) ** number(b)


def nth_root(number_value, degree):
    """Return the real nth root; even roots require nonnegative input."""
    if type(degree) is not int or degree < 1 or (degree % 2 == 0 and number_value < 0):
        raise ValueError('Invalid real root.')
    return sp.real_root(number(number_value), degree)


def logarithm(number_value, base):
    """Compute the logarithm to the specified positive base (not 1)."""
    if number_value <= 0 or base <= 0 or base == 1:
        raise ValueError('Invalid real logarithm.')
    return sp.log(number(number_value), number(base))


def exponential(number_value):
    """Compute e raised to the given number."""
    return sp.exp(number(number_value))


def sine(angle):
    """Compute sine of an angle in radians."""
    return sp.sin(number(angle))


def cosine(angle):
    """Compute cosine of an angle in radians."""
    return sp.cos(number(angle))



"""Category B: symbolic calculus and equation solving with SymPy."""



def _univariate(expression, variable):
    env = symbols([variable])
    return parse(expression, env), env[variable]


def derivative(expression, variable):
    """First derivative of a one-variable expression."""
    f, x = _univariate(expression, variable)
    return sp.diff(f, x)


def higher_order_derivative(expression, variable, order):
    """Derivative of order 2 or higher."""
    if type(order) is not int or order < 2:
        raise ValueError('Order must be at least 2.')
    f, x = _univariate(expression, variable)
    return sp.diff(f, x, order)


def partial_derivative(expression, variables, variable):
    """First partial derivative, holding other declared variables fixed."""
    env = symbols(variables)
    if len(env) < 2 or variable not in env:
        raise ValueError('Choose a variable from at least two declared variables.')
    return sp.diff(parse(expression, env), env[variable])


def indefinite_integral(expression, variable):
    """Return an antiderivative; the arbitrary additive constant is implicit."""
    f, x = _univariate(expression, variable)
    return sp.integrate(f, x)


def definite_integral(expression, variable, lower, upper):
    """Integrate over finite bounds."""
    f, x = _univariate(expression, variable)
    return sp.integrate(f, (x, number(lower), number(upper)))


def limit(expression, variable, point, side):
    """One-sided or two-sided limit at a finite point."""
    f, x = _univariate(expression, variable)
    return sp.limit(f, x, number(point), dir={'left': '-', 'right': '+', 'both': '+-'}[side])


def solve_equation(expression, variable):
    """Find real symbolic solutions of expression = 0."""
    f, x = _univariate(expression, variable)
    return sp.solveset(f, x, domain=sp.S.Reals)


def numerical_root(expression, variable, guess):
    """Numerically approximate one real root near a starting guess."""
    f, x = _univariate(expression, variable)
    return sp.nsolve(f, x, number(guess))


def solve_ode(rhs, variable, dependent):
    """Solve an explicit first-order ODE y'(x) = rhs(x,y)."""
    env = symbols([variable, dependent])
    x, y = env[variable], env[dependent]
    yx = sp.Function(dependent)(x)
    equation = sp.Eq(sp.diff(yx, x), parse(rhs, env).subs(y, yx))
    return sp.dsolve(equation, yx)


def taylor_series(expression, variable, point, degree):
    """Return the Taylor polynomial through the requested degree."""
    if type(degree) is not int or degree < 0:
        raise ValueError('Degree must be nonnegative.')
    f, x = _univariate(expression, variable)
    return sp.series(f, x, number(point), degree + 1).removeO()



"""Category C: linear algebra and multivariate matrix analysis."""


def matrix_multiply(matrix_a, matrix_b):
    """Matrix product A*B (not elementwise multiplication)."""
    return matrix(matrix_a) * matrix(matrix_b)


def matrix_inverse(matrix_a):
    """Inverse of an invertible square matrix."""
    return matrix(matrix_a).inv()


def matrix_transpose(matrix_a):
    """Exchange rows and columns."""
    return matrix(matrix_a).T


def determinant(matrix_a):
    """Signed determinant of a square matrix."""
    return matrix(matrix_a).det()


def matrix_rank(matrix_a):
    """Number of linearly independent rows or columns."""
    return matrix(matrix_a).rank()


def eigenvalues(matrix_a):
    """Return eigenvalues and algebraic multiplicities."""
    return matrix(matrix_a).eigenvals()


def eigenvectors(matrix_a):
    """Return a basis of each eigenspace; do not request eigenvalues alone."""
    return [basis for _, _, basis in matrix(matrix_a).eigenvects()]


def linear_system(matrix_a, vector_b):
    """Solve A*x=b, including parametric solutions if applicable."""
    return sp.linsolve((matrix(matrix_a), sp.Matrix([number(v) for v in vector_b])))


def jacobian(expressions, variables):
    """First-order derivative matrix of a vector-valued function."""
    env = symbols(variables)
    return sp.Matrix([parse(f, env) for f in expressions]).jacobian(list(env.values()))


def hessian(expression, variables):
    """Second-order partial derivative matrix of a scalar function."""
    env = symbols(variables)
    return sp.hessian(parse(expression, env), list(env.values()))





