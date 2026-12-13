using System;

public static class AttentionTests
{
    private static readonly Attention Model = new Attention();

    public static int Main()
    {
        Action[] tests =
        {
            MatchesOriginal, ScaledScores, ExtremeLogits, UnequalLengths,
            OneKey, EmptyQuery, InvalidArguments, NonFiniteResults, AllocationCheck
        };
        foreach (var test in tests)
        {
            try
            {
                test();
                Console.WriteLine($"PASS {test.Method.Name}");
            }
            catch (Exception ex)
            {
                Console.Error.WriteLine($"FAIL {test.Method.Name} — {ex}");
                return 1;
            }
        }
        Console.WriteLine($"All {tests.Length} checks passed.");
        return 0;
    }

    private static void MatchesOriginal()
    {
        var random = new Random(42);
        double[,] Matrix(int rows, int width)
        {
            var data = new double[rows, width];
            for (int i = 0; i < rows; i++)
                for (int j = 0; j < width; j++)
                    data[i, j] = random.NextDouble() * 2 - 1;
            return data;
        }

        for (int n = 1; n <= 32; n++)
        {
            var q = Matrix(n, 5);
            var k = Matrix(n, 5);
            var v = Matrix(n, 3);
            Equal(OriginalAttention.Forward(q, k, v), Model.Forward(q, k, v));
        }
    }

    private static void ScaledScores()
    {
        double[,] q = { { 1, 1, 1, 1 } };
        double[,] k = { { 1, 1, 0, 0 }, { 0, 0, 0, 0 } };
        double[,] v = { { 1 }, { 0 } };
        // Width four turns the raw scores [2, 0] into [1, 0].
        Equal(new double[,] { { 0.8807970779778823 } }, Model.Forward(q, k, v));
        Equal(new double[,] { { 0.7310585786300049 } }, Model.ForwardScaled(q, k, v));
    }

    private static void ExtremeLogits()
    {
        double[,] q = { { 1 } };
        double[,] v = { { 1 }, { 0 } };
        foreach (double offset in new[] { 1000.0, -1000.0 })
        {
            double[,] k = { { offset }, { offset - 1 } };
            Equal(new double[,] { { 0.7310585786300049 } }, Model.Forward(q, k, v));
        }
    }

    private static void UnequalLengths()
    {
        double[,] q = { { 0 }, { Math.Log(2) } };
        double[,] k = { { 0 }, { 1 }, { 2 } };
        double[,] v = { { 1, 2 }, { 3, 4 }, { 5, 6 } };
        // First row uses equal weights, second uses [1, 2, 4] / 7.
        Equal(new double[,] { { 3, 4 }, { 27.0 / 7, 34.0 / 7 } }, Model.Forward(q, k, v));
    }

    private static void OneKey()
    {
        double[,] q = { { -2 }, { 0 }, { 6 } };
        double[,] k = { { 10 } };
        double[,] v = { { 5, -4 } };
        Equal(new double[,] { { 5, -4 }, { 5, -4 }, { 5, -4 } }, Model.Forward(q, k, v));
    }

    private static void EmptyQuery()
    {
        Equal(new double[0, 4], Model.Forward(new double[0, 2], new double[3, 2], new double[3, 4]));
    }

    private static void InvalidArguments()
    {
        var a = new double[1, 1];
        Throws<ArgumentNullException>(() => Model.Forward(null!, a, a));
        Throws<ArgumentNullException>(() => Model.Forward(a, null!, a));
        Throws<ArgumentNullException>(() => Model.Forward(a, a, null!));
        Throws<ArgumentException>(() => Model.Forward(new double[1, 2], a, a));
        Throws<ArgumentException>(() => Model.Forward(a, a, new double[2, 1]));
        Throws<ArgumentException>(() => Model.Forward(a, new double[0, 1], new double[0, 1]));
        Throws<ArgumentException>(() => Model.ForwardScaled(new double[1, 0], new double[1, 0], a));
        Throws<ArgumentException>(() => Model.Forward(a, a, new double[1, 0]));
    }

    private static void NonFiniteResults()
    {
        double[,] one = { { 1 } };
        double[,] huge = { { double.MaxValue } };
        Throws<ArithmeticException>(() => Model.Forward(huge, huge, one));
        Throws<ArithmeticException>(() => Model.Forward(one, new double[,] { { double.NaN } }, one));
        Throws<ArithmeticException>(() => Model.Forward(one, one, new double[,] { { double.PositiveInfinity } }));
    }

    private static void AllocationCheck()
    {
        var data = new double[512, 8];
        long Measure(Func<double[,], double[,], double[,], double[,]> forward)
        {
            forward(data, data, data); // Warm up before counting managed allocations.
            long before = GC.GetAllocatedBytesForCurrentThread();
            var result = forward(data, data, data);
            long bytes = GC.GetAllocatedBytesForCurrentThread() - before;
            GC.KeepAlive(result);
            return bytes;
        }

        long original = Measure(OriginalAttention.Forward);
        long optimized = Measure(Model.Forward);
        Console.WriteLine($"Allocated bytes including output (512 × 8): {original} -> {optimized}");
        if (optimized >= original / 10)
            throw new Exception("Expected at least a 90% reduction for this input shape.");
    }

    private static void Equal(double[,] expected, double[,] actual)
    {
        if (expected.GetLength(0) != actual.GetLength(0) || expected.GetLength(1) != actual.GetLength(1))
            throw new Exception("Wrong output shape.");
        for (int i = 0; i < expected.GetLength(0); i++)
            for (int j = 0; j < expected.GetLength(1); j++)
                if (!double.IsFinite(actual[i, j]) || Math.Abs(expected[i, j] - actual[i, j]) > 1e-12)
                    throw new Exception($"[{i}, {j}] expected {expected[i, j]}, got {actual[i, j]}.");
    }

    private static void Throws<T>(Action action) where T : Exception
    {
        try { action(); }
        catch (T) { return; }
        throw new Exception($"Expected {typeof(T).Name}.");
    }
}
