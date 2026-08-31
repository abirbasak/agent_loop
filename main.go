package main

import (
	"bufio"
	"context"
	"fmt"
	"math/rand"
	"os"
	"strings"
	"time"

	"google.golang.org/genai"
)

// loadEnv reads key=value pairs from .env and sets them into os.Environ
func loadEnv(filepath string) {
	file, err := os.Open(filepath)
	if err != nil {
		return
	}
	defer file.Close()

	scanner := bufio.NewScanner(file)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		parts := strings.SplitN(line, "=", 2)
		if len(parts) == 2 {
			key := strings.TrimSpace(parts[0])
			val := strings.TrimSpace(parts[1])
			val = strings.Trim(val, `"'`)
			os.Setenv(key, val)
		}
	}
}

type Model struct {
	Name   string
	Client *genai.Client
}

type Tool struct {
	Name        string
	Description string
	LongRunning bool
	Parameters  *genai.Schema
}

type ToolRequest struct {
	Name        string
	Args        map[string]any
	LongRunning bool
}

type AgentOutput struct {
	Text string
}

type Node struct {
	Model       Model
	Instruction string
	Tools       []Tool
	Emit        func(any)
	Chat        *genai.Chat
	Done        bool
}

func NewNode(ctx context.Context, model Model, instruction string, tools []Tool, emit func(any)) *Node {
	var genaiTools []*genai.Tool
	for _, t := range tools {
		params := t.Parameters
		if params == nil {
			params = &genai.Schema{
				Type: genai.TypeObject,
				Properties: map[string]*genai.Schema{
					"city": {
						Type:        genai.TypeString,
						Description: "The city name",
					},
					"destination": {
						Type:        genai.TypeString,
						Description: "The destination city",
					},
				},
			}
		}

		genaiTools = append(genaiTools, &genai.Tool{
			FunctionDeclarations: []*genai.FunctionDeclaration{
				{
					Name:        t.Name,
					Description: t.Description,
					Parameters:  params,
				},
			},
		})
	}

	config := &genai.GenerateContentConfig{
		SystemInstruction: &genai.Content{
			Parts: []*genai.Part{genai.NewPartFromText(instruction)},
		},
		Tools: genaiTools,
	}

	chat, _ := model.Client.Chats.Create(ctx, model.Name, config, nil)

	return &Node{
		Model:       model,
		Instruction: instruction,
		Tools:       tools,
		Emit:        emit,
		Chat:        chat,
	}
}

func (n *Node) handleResponse(resp *genai.GenerateContentResponse) {
	if resp == nil {
		fmt.Println("[LOG-RESPONSE] Empty / nil response received.")
		return
	}

	if len(resp.FunctionCalls()) > 0 {
		for _, call := range resp.FunctionCalls() {
			isLongRunning := false
			for _, t := range n.Tools {
				if t.Name == call.Name && t.LongRunning {
					isLongRunning = true
					break
				}
			}

			fmt.Printf("[LOG-RESPONSE] FunctionCall -> Name: %s, Args: %+v, LongRunning: %v\n", call.Name, call.Args, isLongRunning)
			n.Emit(ToolRequest{
				Name:        call.Name,
				Args:        call.Args,
				LongRunning: isLongRunning,
			})
		}
		return
	}

	fmt.Printf("[LOG-RESPONSE] Text -> %s\n", resp.Text())
	n.Emit(AgentOutput{Text: resp.Text()})
}

func (n *Node) Trigger(ctx context.Context, input string) {
	fmt.Printf("\n>>> [LOG-REQUEST: Trigger] Sending User Text: %q\n", input)
	resp, err := n.Chat.SendMessage(ctx, *genai.NewPartFromText(input))
	if err != nil {
		fmt.Printf("[LOG-ERROR] SendMessage error: %v\n", err)
		return
	}
	n.handleResponse(resp)
}

func (n *Node) Resume(ctx context.Context, parts ...genai.Part) {
	fmt.Printf("\n>>> [LOG-REQUEST: Resume] Resuming with %d part(s)\n", len(parts))
	resp, err := n.Chat.SendMessage(ctx, parts...)
	if err != nil {
		fmt.Printf("[LOG-ERROR] SendMessage error: %v\n", err)
		return
	}
	n.handleResponse(resp)
}

func (n *Node) SetOut(text string) {
	fmt.Printf("\n>>> [LOG-SETOUT] Ending node with manual output: %q\n", text)
	n.Done = true
	n.Emit(AgentOutput{Text: text})
}

func main() {
	// 1. Load .env file
	loadEnv(".env")

	apiKey := os.Getenv("GEMINI_API_KEY")
	if apiKey == "" {
		fmt.Println("Error: GEMINI_API_KEY is not set in environment or .env file.")
		fmt.Println("Please add GEMINI_API_KEY=your_key to /Users/abir/Documents/GitHub/agent_loop/.env")
		return
	}

	ctx := context.Background()
	client, err := genai.NewClient(ctx, nil)
	if err != nil {
		fmt.Printf("Error creating GenAI client: %v\n", err)
		return
	}

	cities := []string{"Tokyo", "London", "New York", "Paris"}
	weatherData := map[string]string{
		"Tokyo":    "18°C",
		"London":   "14°C",
		"New York": "22°C",
		"Paris":    "16°C",
	}
	flightData := map[string]string{
		"Tokyo":    "$850",
		"London":   "$600",
		"New York": "$450",
		"Paris":    "$700",
	}

	model := Model{
		Name:   "gemini-2.5-flash",
		Client: client,
	}

	var node *Node
	node = NewNode(
		ctx,
		model,
		"Answer queries using available tools. When a [SYSTEM NOTIFICATION] arrives with async tool results, report the completed information directly to the user.",
		[]Tool{
			{
				Name:        "city_temperature",
				Description: "Fetches current temperature for a city",
				LongRunning: false,
			},
			{
				Name:        "flight_cost",
				Description: "Calculates flight cost to a destination",
				LongRunning: true,
			},
		},
		func(v any) {
			switch val := v.(type) {
			case ToolRequest:
				city, _ := val.Args["city"].(string)
				if city == "" {
					city, _ = val.Args["destination"].(string)
				}

				if !val.LongRunning {
					switch val.Name {
					case "city_temperature":
						temp := weatherData[city]
						fmt.Printf("[TOOL-EXEC] Immediate sync response for %s: %s\n", val.Name, temp)
						node.Resume(ctx, *genai.NewPartFromFunctionResponse(val.Name, map[string]any{"temperature": temp}))
					}
				} else {
					fmt.Printf("[TOOL-EXEC] Long-running tool %s started -> sending interim status\n", val.Name)
					node.Resume(ctx, *genai.NewPartFromFunctionResponse(val.Name, map[string]any{"status": fmt.Sprintf("waiting for %s to respond", val.Name)}))

					time.AfterFunc(3*time.Second, func() {
						switch val.Name {
						case "flight_cost":
							cost := flightData[city]
							msg := fmt.Sprintf("[SYSTEM NOTIFICATION: Tool '%s' completed for destination '%s'. Result: %s]", val.Name, city, cost)
							fmt.Printf("\n[TOOL-ASYNC-COMPLETE] Timer fired for %s -> Sending system notification\n", val.Name)
							node.Resume(ctx, *genai.NewPartFromText(msg))
						}
					})
				}
			case AgentOutput:
				fmt.Printf("[AGENT-OUTPUT]: %s\n", val.Text)
			}
		},
	)

	count := 0
	for !node.Done {
		count++
		if count > 2 {
			node.SetOut("Thank you!")
		} else {
			city := cities[rand.Intn(len(cities))]
			fmt.Printf("\n========================================\n[TURN %d] User Query 1: What is the temperature of %s?\n========================================\n", count, city)
			node.Trigger(ctx, fmt.Sprintf("What is the temperature of %s?", city))

			time.Sleep(1 * time.Second)
			if !node.Done {
				fmt.Printf("\n========================================\n[TURN %d] User Query 2: How much is the flight cost to %s?\n========================================\n", count, city)
				node.Trigger(ctx, fmt.Sprintf("How much is the flight cost to %s?", city))
			}
		}
	}

	fmt.Println("\nExecution loop finished. Waiting 5s for pending async timers...")
	time.Sleep(5 * time.Second)
	fmt.Println("Done.")
}
