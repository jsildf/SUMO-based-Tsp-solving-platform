# AI Agent Logistics Scheduling System

An intelligent logistics scheduling system powered by AI, featuring TSP (Traveling Salesman Problem) solving, benchmark testing, and SUMO visualization.

## Features

- **AI-Powered Task Processing**: Natural language interaction for logistics task management
- **Multiple TSP Algorithms**: Support for Nearest Neighbor, Genetic Algorithm, Simulated Annealing, and Ant Colony Optimization
- **Benchmark Testing**: Comprehensive performance evaluation and comparison of algorithms
- **SUMO Visualization**: Real-time route visualization using SUMO traffic simulator
- **Unified Export**: Export benchmark results in JSON, CSV, and Text formats with node interval analysis
- **Historical Analysis**: Analyze historical benchmark data by node intervals

## Project Structure

```
sumo-agent/
├── src/
│   ├── algorithms/         # TSP algorithm implementations
│   │   ├── base.py
│   │   ├── aco.py         # Ant Colony Optimization
│   │   └── simulated_annealing.py
│   ├── benchmarks/         # Benchmark testing modules
│   │   ├── benchmark_api.py
│   │   ├── unified_exporter.py
│   │   └── visualizer.py
│   ├── config/            # Configuration files
│   │   └── config.py
│   ├── core/              # Core services
│   │   ├── agent.py       # Main agent service
│   │   ├── agent_stable.py
│   │   ├── benchmark.py
│   │   └── tsp_solver.py
│   ├── ui/                # User interface
│   │   └── UI_new.py
│   └── visualization/     # SUMO visualization
│       ├── highlight_1_fixed.py
│       ├── sumo_traci_integration.py
│       └── highlight_simple.py
├── data/                  # Data files
├── benchmark_results/     # Benchmark output directory
├── start_all.py          # Main startup script
└── requirements.txt      # Python dependencies
```

## Requirements

- Python 3.8+
- SUMO (Simulation of Urban MObility)
- Required Python packages (see requirements.txt)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd sumo-agent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
   - Copy `.env.example` to `.env`
   - Set your API keys for LLM providers (DeepSeek or ZhiTu)

## Configuration

Create a `.env` file in the project root with the following variables:

```env
# LLM Provider Configuration
LLM_PROVIDER=zhitu  # or 'deepseek'

# ZhiTu AI (GLM-4)
ZHITU_API_KEY=your_zhitu_api_key
ZHITU_BASE_URL=https://open.bigmodel.cn/api/paas/v4
ZHITU_MODEL=glm-4-flash

# DeepSeek AI
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat
```

## Usage

### Start All Services

Use the main startup script to launch all services:

```bash
python start_all.py
```

This will start:
- TSP Service (port 5001)
- Benchmark API (port 5002)
- Agent Service (port 5000)
- SUMO Visualization (port 5555)
- UI Application

### Individual Services

You can also start services individually:

```bash
# TSP Service
python src/core/tsp.py

# Benchmark API
python src/benchmarks/benchmark_api.py

# Agent Service
python src/core/agent.py

# SUMO Visualization
python src/visualization/highlight_1_fixed.py

# UI Application
python src/ui/UI_new.py
```

### Using the UI

Once all services are running, the UI will open automatically. You can:

1. **Plan Route**: Enter natural language commands like "Plan a route for 20 delivery points"
2. **Run Benchmark**: Test and compare algorithm performance
3. **Export Results**: Save benchmark results in various formats
4. **View History**: Analyze historical benchmark data
5. **Visualize in SUMO**: See routes visualized in real-time

### API Endpoints

#### Agent Service (Port 5000)
- `POST /chat` - Send messages to the AI agent
- `POST /health` - Health check

#### TSP Service (Port 5001)
- `POST /generate_tasks` - Generate random delivery tasks
- `POST /tsp_solve` - Solve TSP problem
- `POST /benchmark` - Run benchmark tests

#### Benchmark API (Port 5002)
- `POST /api/benchmark/run` - Run benchmark
- `POST /api/benchmark/run_multi_node` - Run multi-node benchmark
- `POST /api/benchmark/export` - Export benchmark results
- `POST /api/benchmark/analyze_history` - Analyze historical data

## TSP Algorithms

The system supports multiple TSP solving algorithms:

1. **Nearest Neighbor**: Fast greedy algorithm, suitable for small-scale problems
2. **Genetic Algorithm**: Population-based evolutionary algorithm, good for medium-scale problems
3. **Simulated Annealing**: Probabilistic technique for approximating global optimum
4. **Ant Colony Optimization**: Swarm intelligence algorithm, effective for complex problems

## Benchmark Testing

### Single-Node Benchmark
Test a specific number of delivery points with all algorithms.

### Multi-Node Benchmark
Test multiple node counts (e.g., 20, 30, 40, 50) to analyze algorithm scalability.

### Export Formats
- **JSON**: Complete structured data
- **CSV**: Tabular format for spreadsheet analysis
- **Text**: Human-readable report

### Node Interval Analysis
Results are automatically grouped by node intervals (default: 10 nodes) for consistent comparison across different test scales.

## SUMO Visualization

The system integrates with SUMO for real-time route visualization:

- **Optimal Path Highlighting**: Displays only the best route found
- **Node Highlighting**: Visual distinction between depot and delivery points
- **Real-time Updates**: Dynamic route updates as new solutions are found

## Development

### Adding New Algorithms

1. Implement the algorithm in `src/algorithms/`
2. Inherit from `BaseTSPAlgorithm`
3. Register in the algorithm factory

### Extending Benchmarks

Modify `src/benchmarks/benchmark_api.py` to add new benchmark scenarios or metrics.

## Troubleshooting

### SUMO Not Starting
- Ensure SUMO is installed and in system PATH
- Check SUMO configuration file paths

### Service Connection Issues
- Verify all ports are available
- Check firewall settings
- Review service logs for errors

### LLM API Errors
- Verify API keys are correctly set in `.env`
- Check API rate limits
- Ensure network connectivity

## License

[Your License Here]

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- SUMO (Simulation of Urban MObility)
- TraCI (Traffic Control Interface)
- OpenAI/DeepSeek/ZhiTu for LLM APIs
