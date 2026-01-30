#include <iostream>
#include <iomanip>
#include <vector>
#include <cmath>
#include <cstdio>
#include <fstream>

using namespace std;

const int N = 100;
const double a = 0.0;
const double b = 2.0;
const double h = (b - a) / N;
const int max_iter = 100;
const double tol = 1e-6;

const double EPS = 1e-8;
const int MAX_ITER = 100;
const int STEPS = 1000;

std::vector<double> systemFunc(const std::vector<double> &vars)
{
    double x = vars[0];
    double y = vars[1];
    double z = vars[2];

    return {
        x * x + y * y + z * z - 1,
        2 * x * x + y * y - 4 * z,
        3 * x * x - 4 * y + z * z};
}

std::vector<std::vector<double>> jacobianFunc(const std::vector<double> &vars)
{
    double x = vars[0];
    double y = vars[1];
    double z = vars[2];

    return {
        {2 * x, 2 * y, 2 * z},
        {4 * x, 2 * y, -4},
        {6 * x, -4, 2 * z}};
}

std::vector<double> solveLinear3x3(std::vector<std::vector<double>> A, std::vector<double> b)
{
    const int n = 3;

    for (int i = 0; i < n; ++i)
    {
        int maxRow = i;
        for (int k = i + 1; k < n; ++k)
            if (std::abs(A[k][i]) > std::abs(A[maxRow][i]))
                maxRow = k;

        std::swap(A[i], A[maxRow]);
        std::swap(b[i], b[maxRow]);

        for (int k = i + 1; k < n; ++k)
        {
            double factor = A[k][i] / A[i][i];
            for (int j = i; j < n; ++j)
                A[k][j] -= factor * A[i][j];
            b[k] -= factor * b[i];
        }
    }

    std::vector<double> x(n);
    for (int i = n - 1; i >= 0; --i)
    {
        x[i] = b[i];
        for (int j = i + 1; j < n; ++j)
            x[i] -= A[i][j] * x[j];
        x[i] /= A[i][i];
    }

    return x;
}

bool newtonSolve(std::vector<double> &approx)
{
    for (int iter = 0; iter < MAX_ITER; ++iter)
    {
        auto F = systemFunc(approx);
        auto J = jacobianFunc(approx);

        std::vector<double> delta = solveLinear3x3(J, {-F[0], -F[1], -F[2]});

        for (int i = 0; i < 3; ++i)
            approx[i] += delta[i];

        double norm = std::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2] / std::max(std::max(delta[0], delta[1]), delta[2]));
        if (norm < EPS)
            return true;
    }
    return false;
}

void solveSystem()
{
    std::vector<std::vector<double>> starts = {
        {0.5, 0.5, 0.5},
        {-0.5, 0.5, 0.5}};

    for (int i = 0; i < starts.size(); ++i)
    {
        std::vector<double> root = starts[i];
        if (newtonSolve(root))
        {
            std::cout << "Решение #" << i + 1 << ":\n";
            std::cout << std::fixed << std::setprecision(6);
            std::cout << "x = " << root[0] << "\n";
            std::cout << "y = " << root[1] << "\n";
            std::cout << "z = " << root[2] << "\n\n";
        }
        else
        {
            std::cout << "Начальное приближение #" << i + 1 << " не сошлось.\n";
        }
    }
}

void initGrid(std::vector<double> &x, std::vector<double> &y)
{
    for (int i = 0; i <= N; ++i)
    {
        x[i] = a + i * h;
        y[i] = 0.0;
    }
}

bool thomasIteration(std::vector<double> &x, std::vector<double> &y)
{
    std::vector<double> alpha(N + 1, 0.0);
    std::vector<double> beta(N + 1, 0.0);

    // Левое граничное условие: u'(0) = u(0)^2 + 1
    double denom = 1 + 2 * h * y[0];
    alpha[1] = 1.0 / denom;
    beta[1] = (y[1] - y[0] - h * (std::pow(y[0], 2) + 1)) / denom;

    for (int i = 1; i < N; ++i)
    {
        double F_i = y[i - 1] - 2 * y[i] + y[i + 1] - h * h * (x[i] * x[i] + std::pow(y[i], 3));
        double A = 1.0;
        double B = -2.0 - 3.0 * h * h * std::pow(y[i], 2);
        double C = 1.0;
        double D = -F_i;

        alpha[i + 1] = -C / (B + A * alpha[i]);
        beta[i + 1] = (D - A * beta[i]) / (B + A * alpha[i]);
    }

    // Правое граничное условие: u'(2) + u(2) = 3
    double F_N = -(h * std::pow(y[N], 2) + y[N] - y[N - 1]);
    denom = 1.0 + 2.0 * h * y[N];
    alpha[N] = -1.0 / denom;
    beta[N] = -F_N / denom;

    std::vector<double> delta_y(N + 1, 0.0);
    delta_y[N] = beta[N];

    for (int i = N - 1; i >= 0; --i)
    {
        delta_y[i] = alpha[i + 1] * delta_y[i + 1] + beta[i + 1];
    }

    double max_delta = 0.0;
    for (int i = 0; i <= N; ++i)
    {
        y[i] += delta_y[i];
        if (std::abs(delta_y[i]) > max_delta)
            max_delta = std::abs(delta_y[i] / (y[i] != 0.0 ? y[i] : 1.0));
    }

    return max_delta < tol;
}

void solveBVP(std::vector<double> &x, std::vector<double> &y)
{
    for (int iter = 0; iter < max_iter; ++iter)
    {
        if (thomasIteration(x, y))
        {
            std::cout << "Сошлось за " << iter << " итераций\n";
            return;
        }
    }
    // std::cout << "Предупреждение: метод не сошёлся за " << max_iter << " итераций.\n";
}

void plotResult(const std::vector<double> &x, const std::vector<double> &y)
{
    std::ofstream file("output.txt");
    if (!file)
    {
        std::cerr << "Ошибка записи в файл output.txt.\n";
        return;
    }

    for (int i = 0; i <= N; ++i)
    {
        file << x[i] << " " << y[i] << "\n";
    }

    file.close();
    std::cout << "Данные сохранены в файл 'output.txt'.\n";
}

int main()
{
    solveSystem();

    std::vector<double> x(N + 1);
    std::vector<double> y(N + 1);

    initGrid(x, y);
    solveBVP(x, y);
    plotResult(x, y);

    return 0;
}
