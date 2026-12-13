using System;

/// <summary>Fixed-capacity key and value storage for one sequence and one attention head.</summary>
public sealed class AttentionKvCache
{
    private readonly int keyWidth;
    private readonly int valueWidth;
    private readonly double scale;
    private readonly double[] keys;
    private readonly double[] values;
    private readonly double[] scores;
    private readonly double[] result;

    public int Count { get; private set; }
    public int Capacity => scores.Length;

    public AttentionKvCache(int capacity, int keyWidth, int valueWidth, bool scaled = true)
    {
        if (capacity <= 0) throw new ArgumentOutOfRangeException(nameof(capacity));
        if (keyWidth <= 0) throw new ArgumentOutOfRangeException(nameof(keyWidth));
        if (valueWidth <= 0) throw new ArgumentOutOfRangeException(nameof(valueWidth));

        this.keyWidth = keyWidth;
        this.valueWidth = valueWidth;
        scale = scaled ? 1.0 / Math.Sqrt(keyWidth) : 1.0;
        keys = new double[checked(capacity * keyWidth)];
        values = new double[checked(capacity * valueWidth)];
        scores = new double[capacity];
        result = new double[valueWidth];
    }

    /// <summary>Starts a new sequence, reusing the allocated buffers.</summary>
    public void Reset() => Count = 0;

    /// <summary>
    /// Appends one token and writes its attention over the prefix, including itself.
    /// An unsuccessful step leaves the prefix and destination unchanged.
    /// </summary>
    public void ForwardStep(ReadOnlySpan<double> query, ReadOnlySpan<double> key,
        ReadOnlySpan<double> value, Span<double> destination)
    {
        if (query.Length != keyWidth) throw new ArgumentException("Wrong query width.", nameof(query));
        if (key.Length != keyWidth) throw new ArgumentException("Wrong key width.", nameof(key));
        if (value.Length != valueWidth) throw new ArgumentException("Wrong value width.", nameof(value));
        if (destination.Length != valueWidth)
            throw new ArgumentException("Wrong output width.", nameof(destination));
        if (Count == Capacity) throw new InvalidOperationException("The cache is full.");

        // Stage the token in the next unused slot. Commit Count only after success.
        key.CopyTo(keys.AsSpan(Count * keyWidth, keyWidth));
        value.CopyTo(values.AsSpan(Count * valueWidth, valueWidth));
        Span<double> weights = scores.AsSpan(0, Count + 1);
        double maxScore = double.NegativeInfinity;
        for (int i = 0; i < weights.Length; i++)
        {
            int offset = i * keyWidth;
            double dot = 0;
            for (int k = 0; k < keyWidth; k++)
                dot += query[k] * keys[offset + k];
            if (!double.IsFinite(dot))
                throw new ArithmeticException("A query-key dot product is not finite.");

            weights[i] = dot * scale;
            if (weights[i] > maxScore) maxScore = weights[i];
        }
        double sum = Attention.ExponentiateScores(weights, maxScore);

        Array.Clear(result, 0, result.Length);
        for (int i = 0; i < weights.Length; i++)
        {
            int offset = i * valueWidth;
            double weight = weights[i] / sum;
            for (int j = 0; j < valueWidth; j++)
                result[j] += weight * values[offset + j];
        }
        for (int j = 0; j < valueWidth; j++)
            if (!double.IsFinite(result[j]))
                throw new ArithmeticException("A weighted value is not finite.");

        result.AsSpan().CopyTo(destination);
        Count++;
    }
}
