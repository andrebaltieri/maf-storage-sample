using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Agents.AI;
using Microsoft.Extensions.AI;
using Microsoft.Extensions.Configuration;

var config = new ConfigurationBuilder()
    .AddUserSecrets<Program>()
    .Build();

var apikey = config["OpenAi:ApiKey"]
             ?? throw new InvalidOperationException("Set OpenAi:ApiKey");

var agent2 = new OpenAI.OpenAIClient(apikey)
    .GetChatClient("gpt-4o-mini")
    .AsIChatClient()
    .AsAIAgent(new ChatClientAgentOptions
    {
        ChatOptions = new() { Instructions = "You are a helpful assistant." },
        Name = "HelloAgent2",
        ChatHistoryProvider = new LocalFileChatHistoryProvider(),
    });

var session = await agent2.CreateSessionAsync();
// Console.WriteLine(await agent2.RunAsync("Hello! What's the square root of 9?", session));
// Console.WriteLine(await agent2.RunAsync("My name is Alice", session));
Console.WriteLine(await agent2.RunAsync("What is my name?", session));

public class LocalFileChatHistoryProvider : ChatHistoryProvider
{
    private readonly ProviderSessionState<State> _sessionState;
    private readonly string _filePath;

    public LocalFileChatHistoryProvider(string fileName = "C:\\dev\\chat-history.json")
    {
        _filePath = Path.Combine(AppContext.BaseDirectory, fileName);
        _sessionState = new ProviderSessionState<State>(
            stateInitializer: _ => LoadFromFile(),
            stateKey: GetType().Name);
    }

    protected override ValueTask<IEnumerable<ChatMessage>> ProvideChatHistoryAsync(
        InvokingContext context,
        CancellationToken cancellationToken = default) =>
        new(_sessionState.GetOrInitializeState(context.Session).Messages);

    protected override ValueTask StoreChatHistoryAsync(
        InvokedContext context,
        CancellationToken cancellationToken = default)
    {
        var state = _sessionState.GetOrInitializeState(context.Session);

        var allNewMessages = context.RequestMessages.Concat(context.ResponseMessages ?? []);
        state.Messages.AddRange(allNewMessages);

        _sessionState.SaveState(context.Session, state);

        SaveToFile(state);

        return default;
    }

    private State LoadFromFile()
    {
        if (!File.Exists(_filePath))
            return new State();

        var json = File.ReadAllText(_filePath);
        return JsonSerializer.Deserialize<State>(json) ?? new State();
    }

    private void SaveToFile(State state)
    {
        var json = JsonSerializer.Serialize(state, new JsonSerializerOptions { WriteIndented = true });
        File.WriteAllText(_filePath, json);
    }

    public sealed class State
    {
        [JsonPropertyName("messages")] public List<ChatMessage> Messages { get; set; } = [];
    }
}