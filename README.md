# Agent Loop (Go)

A lightweight Go prototype demonstrating single-node agentic execution using Google GenAI SDK (`google.golang.org/genai`), supporting synchronous tools and asynchronous long-running tool callbacks.

## Features
- **`Node`**: Encapsulates Model, Instruction, Tools, Chat session, and lifecycle state.
- **Synchronous Tools** (`city_temperature`): Immediate tool resolution and single-turn response.
- **Asynchronous Long-Running Tools** (`flight_cost`): Immediate intermediate status acknowledgment, followed by an asynchronous background resume via structured system notification without blocking interleaved user queries.
- **`SetOut`**: Explicit early termination without additional model invocation.

## Requirements
- Go 1.22+
- `GEMINI_API_KEY` set in environment

## Running
```bash
export GEMINI_API_KEY="your-api-key"
go run main.go
```
