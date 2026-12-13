using System;

// Reference for regression and allocation checks only. This reproduces the
// original square, unscaled calculation and intentionally uses naive softmax.
internal static class OriginalAttention
{
    public static double[,] Forward(double[,] query, double[,] key, double[,] value)
    {
        int n = query.GetLength(0);
        var weights = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < n; j++)
            {
                for (int k = 0; k < query.GetLength(1); k++)
                    weights[i, j] += query[i, k] * key[j, k];
                weights[i, j] = Math.Exp(weights[i, j]);
            }
        }

        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < n; j++)
                sum += weights[i, j];
            for (int j = 0; j < n; j++)
                weights[i, j] /= sum;
        }

        var output = new double[n, value.GetLength(1)];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < value.GetLength(1); j++)
                for (int k = 0; k < n; k++)
                    output[i, j] += weights[i, k] * value[k, j];
        return output;
    }
}
