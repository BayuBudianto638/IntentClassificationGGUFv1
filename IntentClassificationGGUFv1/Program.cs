using LLama;
using LLama.Common;
using LLama.Native;
using Microsoft.Extensions.Logging.Abstractions;

namespace IntentClassifier
{
    class Program
    {
        static async Task Main(string[] args)
        {
            NativeLogConfig.llama_log_set(NullLogger.Instance);

            string modelPath = @"E:\AI_CS\models\intent_classifier\intentmodel.gguf";

            Console.WriteLine("========================================");
            Console.WriteLine(" Customer Service Agent Intent Classifier");
            Console.WriteLine("========================================\n");

            var parameters = new ModelParams(modelPath)
            {
                ContextSize = 512,
                GpuLayerCount = 0
            };

            Console.WriteLine("Loading model...");
            using var weights = LLamaWeights.LoadFromFile(parameters);
            using var embedder = new LLamaEmbedder(weights, parameters);

            Console.WriteLine("Ready!\n");

            var intents = new Dictionary<string, string>
            {
                ["HRLeave"] = "leave vacation day off annual leave cuti izin sisa cuti berapa hari",
                ["HRPayroll"] = "salary payroll gaji payment payslip kapan gajian uang masuk",
                ["Order"] = "order delivery tracking shipment barang pesanan status order",
                ["TechSupportBot"] = "error crash bug issue problem aplikasi tidak bisa rusak",
                ["CustomerService"] = "customer service help assistance bantuan butuh bantuan",
                ["Greetings"] = "hello hi hey halo bro selamat pagi",
                ["Unknown"] = "random unrelated unclear tidak jelas"
            };

            Console.WriteLine("Computing intent embeddings...");
            var intentEmbeddings = new Dictionary<string, float[]>();

            foreach (var intent in intents)
            {
                var emb = await embedder.GetEmbeddings(intent.Value);
                intentEmbeddings[intent.Key] = emb.First();
                Console.Write(".");
            }

            Console.WriteLine("\nReady to classify!\n");
            Console.WriteLine(new string('-', 50));

            while (true)
            {
                Console.ForegroundColor = ConsoleColor.Green;
                Console.Write("User: ");
                Console.ResetColor();

                string? input = Console.ReadLine();
                if (string.IsNullOrWhiteSpace(input) || input.ToLower() == "exit")
                    break;

                try
                {
                    var msgEmb = await embedder.GetEmbeddings(input);
                    float[] msgVec = msgEmb.First();

                    var scores = new Dictionary<string, float>();

                    float bestScore = -1f;
                    string bestIntent = "Unknown";

                    foreach (var intent in intentEmbeddings)
                    {
                        float score = CosineSimilarity(msgVec, intent.Value);

                        if (score > bestScore)
                        {
                            bestScore = score;
                            bestIntent = intent.Key;
                        }
                    }

                    float confidence = (bestScore + 1f) / 2f;

                    if (confidence < 0.65f)
                        bestIntent = "Unknown";

                    Console.ForegroundColor =
                        bestIntent == "Unknown" ? ConsoleColor.Yellow : ConsoleColor.Cyan;

                    Console.WriteLine($"Intent: {bestIntent} ({confidence:P2})\n");
                    Console.ResetColor();
                }
                catch (Exception ex)
                {
                    Console.WriteLine($"Error: {ex.Message}\n");
                }
            }
        }

        static float CosineSimilarity(float[] a, float[] b)
        {
            float dot = 0, magA = 0, magB = 0;

            for (int i = 0; i < a.Length; i++)
            {
                dot += a[i] * b[i];
                magA += a[i] * a[i];
                magB += b[i] * b[i];
            }

            return dot / (float)(Math.Sqrt(magA) * Math.Sqrt(magB));
        }
    }
}