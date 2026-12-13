using System;
using System.Globalization;

public static class Example
{
    public static void Main()
    {
        // The first query favors the first key. The second matches both equally.
        double[,] query = { { 1, 0 }, { 0, 0 } };
        double[,] key   = { { 1, 0 }, { 0, 1 } };
        double[,] value = { { 10 }, { 20 } };

        var attention = new Attention();
        var plain = attention.Forward(query, key, value);
        var scaled = attention.ForwardScaled(query, key, value);

        Console.WriteLine("Query       Forward    ForwardScaled");
        for (int i = 0; i < query.GetLength(0); i++)
        {
            Console.WriteLine(string.Format(CultureInfo.InvariantCulture,
                "[{0}, {1}]   {2,10:F6}       {3,10:F6}",
                query[i, 0], query[i, 1], plain[i, 0], scaled[i, 0]));
        }
    }
}
