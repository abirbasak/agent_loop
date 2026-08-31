package main

import (
	"context"
	"fmt"
	"math/rand"
	"time"

	"google.golang.org/genai"
)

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

			n.Emit(ToolRequest{
				Name:        call.Name,
				Args:        call.Args,
				LongRunning: isLongRunning,
			})
		}
		return
	}

	n.Emit(AgentOutput{Text: resp.Text()})
}

func (n *Node) Trigger(ctx context.Context, input string) {
	resp, _ := n.Chat.SendMessage(ctx, *genai.NewPartFromText(input))
	n.handleResponse(resp)
}

func (n *Node) Resume(ctx context.Context, parts ...genai.Part) {
	resp, _ := n.Chat.SendMessage(ctx, parts...)
	n.handleResponse(resp)
}

func (n *Node) SetOut(text string) {
	n.Done = true
	n.Emit(AgentOutput{Text: text})
}

func main() {
	ctx := context.Background()
	client, err := genai.NewClient(ctx, nil)
	if err != nil {
		fmt.Println("Error creating client:", err)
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
						node.Resume(ctx, *genai.NewPartFromFunctionResponse(val.Name, map[string]any{"temperature": temp}))
					}
				} else {
					node.Resume(ctx, *genai.NewPartFromFunctionResponse(val.Name, map[string]any{"status": fmt.Sprintf("waiting for %s to respond", val.Name)}))

					time.AfterFunc(3*time.Second, func() {
						switch val.Name {
						case "flight_cost":
							cost := flightData[city]
							node.Resume(ctx, *genai.NewPartFromText(fmt.Sprintf("[SYSTEM NOTIFICATION: Tool '%s' completed for destination '%s'. Result: %s]", val.Name, city, cost)))
						}
					})
				}
			case AgentOutput:
				fmt.Println("Agent Output:", val.Text)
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
			fmt.Printf("\n[User Query 1]: What is the temperature of %s?\n", city)
			node.Trigger(ctx, fmt.Sprintf("What is the temperature of %s?", city))

			time.Sleep(1 * time.Second)
			if !node.Done {
				fmt.Println("\n[User Query 2]: How much is the flight cost?")
				node.Trigger(ctx, "How much is the flight cost?")
			}
		}
	}

	fmt.Println("\nExecution finished. Press Enter to exit...")
	time.Sleep(5 * time.Second)
}
