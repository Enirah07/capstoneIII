import streamlit as st
import sympy as sp
import numpy as np
import matplotlib.pyplot as plt

# ------------------ Bisection Method ------------------
def bisection(expr_str, a, b, tol, max_iter):
    x = sp.symbols('x')
    expr = sp.sympify(expr_str)
    f = sp.lambdify(x, expr, modules=["numpy", "sympy"])

    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have opposite signs.")

    results = []
    for _ in range(max_iter):
        c = (a + b) / 2
        fc = f(c)
        results.append((c, fc))
        if abs(fc) < tol or (b - a) / 2 < tol:
            break
        if fa * fc < 0:
            b = c
            fb = fc
        else:
            a = c
            fa = fc
    return results

# ------------------ Newton-Raphson Method ------------------
def newton_raphson(expr_str, x0, tol, max_iter):
    x = sp.symbols('x')
    expr = sp.sympify(expr_str)
    f = sp.lambdify(x, expr, modules=["numpy", "sympy"])
    f_prime = sp.lambdify(x, sp.diff(expr, x), modules=["numpy", "sympy"])

    results = []
    xi = x0
    for _ in range(max_iter):
        fxi = f(xi)
        fpxi = f_prime(xi)
        if fpxi == 0:
            raise ValueError("Derivative became zero. Try another initial guess.")
        xi_next = xi - fxi / fpxi
        results.append((xi_next, f(xi_next)))
        if abs(xi_next - xi) < tol:
            break
        xi = xi_next
    return results

# ------------------ Runge-Kutta 4th Order ------------------
def runge_kutta_4(expr_str, x0, y0, h, n):
    x, y = sp.symbols('x y')
    expr = sp.sympify(expr_str, evaluate=True)
    f = sp.lambdify((x, y), expr, modules=["numpy", "sympy"])

    results = [(x0, y0)]
    xi, yi = x0, y0
    for _ in range(n):
        k1 = h * f(xi, yi)
        k2 = h * f(xi + h/2, yi + k1/2)
        k3 = h * f(xi + h/2, yi + k2/2)
        k4 = h * f(xi + h, yi + k3)
        yi += (k1 + 2*k2 + 2*k3 + k4) / 6
        xi += h
        results.append((xi, yi))
    return results

# ------------------ Streamlit App ------------------
st.title("📘 Numerical Methods Calculator")
method = st.sidebar.selectbox("Choose Method:", ["Bisection", "Newton-Raphson", "Runge-Kutta 4th Order"])

# ------------------ Bisection ------------------
if method == "Bisection":
    st.header("Bisection Method")
    expr_str = st.text_input("Enter function f(x):", "x**3 - x - 2")
    a = st.number_input("Enter interval start (a):", value=1.0)
    b = st.number_input("Enter interval end (b):", value=2.0)
    tol = st.number_input("Tolerance:", value=0.001)
    max_iter = st.number_input("Max Iterations:", value=25, step=1)

    if st.button("Solve Bisection"):
        try:
            results = bisection(expr_str, a, b, tol, max_iter)
            for xi, fxi in results:
                st.write(f"x = {xi:.6f}, f(x) = {fxi:.6f}")

            # Plot
            xs = np.linspace(a, b, 400)
            x = sp.symbols('x')
            f = sp.lambdify(x, sp.sympify(expr_str), modules=["numpy"])
            ys = f(xs)
            plt.plot(xs, ys, label="f(x)")
            plt.axhline(0, color="black", linestyle="--")
            plt.scatter([r[0] for r in results], [r[1] for r in results], color="red")
            plt.legend()
            st.pyplot(plt)
        except Exception as e:
            st.error(e)

# ------------------ Newton-Raphson ------------------
elif method == "Newton-Raphson":
    st.header("Newton-Raphson Method")
    expr_str = st.text_input("Enter function f(x):", "x**3 - x - 2")
    x0 = st.number_input("Initial guess x0:", value=1.5)
    tol = st.number_input("Tolerance:", value=0.001)
    max_iter = st.number_input("Max Iterations:", value=25, step=1)

    if st.button("Solve Newton-Raphson"):
        try:
            results = newton_raphson(expr_str, x0, tol, max_iter)
            for xi, fxi in results:
                st.write(f"x = {xi:.6f}, f(x) = {fxi:.6f}")

            # Plot
            xs = np.linspace(x0-2, x0+2, 400)
            x = sp.symbols('x')
            f = sp.lambdify(x, sp.sympify(expr_str), modules=["numpy"])
            ys = f(xs)
            plt.plot(xs, ys, label="f(x)")
            plt.axhline(0, color="black", linestyle="--")
            plt.scatter([r[0] for r in results], [r[1] for r in results], color="red")
            plt.legend()
            st.pyplot(plt)
        except Exception as e:
            st.error(e)

# ------------------ Runge-Kutta ------------------
elif method == "Runge-Kutta 4th Order":
    st.header("Runge-Kutta 4th Order")
    st.write("Enter ODE in form dy/dx = f(x, y). Example: `x+y`, `sin(x)+y**2`, `exp(x)-y`")

    expr_str = st.text_input("Enter dy/dx = f(x,y):", "x + y")
    x0 = st.number_input("Initial x0:", value=0.0)
    y0 = st.number_input("Initial y0:", value=1.0)
    h = st.number_input("Step size h:", value=0.1)
    n = st.number_input("Number of steps n:", value=10, step=1)

    if st.button("Solve Runge-Kutta"):
        try:
            results = runge_kutta_4(expr_str, x0, y0, h, n)
            for xi, yi in results:
                st.write(f"x = {xi:.4f}, y = {yi:.4f}")

            # Plot
            xs = [r[0] for r in results]
            ys = [r[1] for r in results]
            plt.plot(xs, ys, marker="o", label="Runge-Kutta Solution")
            plt.xlabel("x")
            plt.ylabel("y")
            plt.legend()
            st.pyplot(plt)
        except Exception as e:
            st.error(e)
