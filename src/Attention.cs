using System;

/// <summary>Single-head dot-product attention over rows of dense matrices.</summary>
public class Attention
{
    /// <summary>Computes softmax(query × keyᵀ) × value, with softmax applied per row.</summary>
    public double[,] Forward(double[,] query, double[,] key, double[,] value)
    {
        return Compute(query, key, value, scaled: false);
    }

    /// <summary>Divides scores by the square root of the key width before softmax.</summary>
    public double[,] ForwardScaled(double[,] query, double[,] key, double[,] value)
    {
        return Compute(query, key, value, scaled: true);
    }

    private static double[,] Compute(double[,] query, double[,] key, double[,] value, bool scaled)
    {
        if (query == null) throw new ArgumentNullException(nameof(query));
        if (key == null) throw new ArgumentNullException(nameof(key));
        if (value == null) throw new ArgumentNullException(nameof(value));

        int queryCount = query.GetLength(0);
        int keyCount = key.GetLength(0);
        int keyWidth = key.GetLength(1);
        int valueWidth = value.GetLength(1);

        if (keyCount == 0 || keyWidth == 0)
            throw new ArgumentException("At least one nonempty key is required.", nameof(key));
        if (query.GetLength(1) != keyWidth)
            throw new ArgumentException("Queries and keys must have the same width.", nameof(query));
        if (value.GetLength(0) != keyCount || valueWidth == 0)
            throw new ArgumentException("Provide one nonempty value row per key.", nameof(value));

        var output = new double[queryCount, valueWidth];
        if (queryCount == 0) return output;

        double scale = scaled ? 1.0 / Math.Sqrt(keyWidth) : 1.0;
        // Only one query's scores are live at a time. Reuse them as weights.
        var weights = new double[keyCount];
        for (int i = 0; i < queryCount; i++)
        {
            double maxScore = double.NegativeInfinity;
            for (int j = 0; j < keyCount; j++)
            {
                double dot = 0;
                for (int k = 0; k < keyWidth; k++)
                    dot += query[i, k] * key[j, k];

                if (!double.IsFinite(dot))
                    throw new ArithmeticException("A query-key dot product is not finite.");

                double score = dot * scale;
                weights[j] = score;
                if (score > maxScore) maxScore = score;
            }

            double sum = ExponentiateScores(weights, maxScore);

            // Read each value row contiguously and normalize before multiplying.
            for (int j = 0; j < keyCount; j++)
            {
                double weight = weights[j] / sum;
                for (int column = 0; column < valueWidth; column++)
                    output[i, column] += weight * value[j, column];
            }

            for (int column = 0; column < valueWidth; column++)
            {
                if (!double.IsFinite(output[i, column]))
                    throw new ArithmeticException("A weighted value is not finite.");
            }
        }

        return output;
    }

    internal static double ExponentiateScores(Span<double> scores, double maxScore)
    {
        // A common shift preserves softmax and makes its largest exponential 1.
        double sum = 0;
        for (int i = 0; i < scores.Length; i++)
        {
            scores[i] = Math.Exp(scores[i] - maxScore);
            sum += scores[i];
        }
        return sum;
    }
}
