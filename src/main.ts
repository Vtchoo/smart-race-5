// Main entry point for Smart Race Neural Network Car Simulation
// TypeScript implementation with p5.js

import p5 from 'p5';
import { Car, breedCars, type CarConfig } from './car';
import { type ActivationFunction } from './neuralNet';

// Simulation configuration
interface SimulationConfig {
    populationSize: number;
    generationTime: number;
    mutationRate: number;
    trackResolution: number;
    carConfig: CarConfig;
}

// Global simulation state
interface SimulationState {
    generation: number;
    cars: Car[];
    bestFitness: number;
    isRunning: boolean;
    currentTime: number;
    trackMap: number[][];
    trackResolution: number;
    showInputs: boolean;
}

class SmartRaceSimulation {
    private p5Instance!: p5;
    private config: SimulationConfig;
    private state: SimulationState;
    private carSprite?: p5.Image;

    constructor() {
        this.config = {
            populationSize: 50,
            generationTime: 30000, // 30 seconds per generation
            mutationRate: 0.1,
            trackResolution: 20,
            carConfig: {
                nnLayers: 2,
                nnNeurons: 8,
                nnInputs: 8,
                nnOutputs: 2,
                nnRange: 1,
                nnMutationRate: 0.1,
                nnActivation: 'relu' as ActivationFunction,
                maxSpeed: 5,
                maxReverse: -2,
                sensorRange: 120
            }
        };

        this.state = {
            generation: 1,
            cars: [],
            bestFitness: 0,
            isRunning: false,
            currentTime: 0,
            trackMap: [],
            trackResolution: this.config.trackResolution,
            showInputs: false
        };

        this.initializeP5();
        this.setupEventListeners();
    }

    private initializeP5(): void {
        const sketch = (p: p5) => {
            this.p5Instance = p;
            
            p.setup = () => {
                const canvas = p.createCanvas(1200, 800);
                canvas.parent(document.body);
                p.background(10);
                
                this.generateTrack();
                this.initializePopulation();
            };

            p.draw = () => {
                this.update(p.deltaTime);
                this.render();
            };

            p.keyPressed = () => {
                if (p.key === ' ') {
                    this.toggleSimulation();
                }
                if (p.key === 's' || p.key === 'S') {
                    this.state.showInputs = !this.state.showInputs;
                }
            };
        };

        new p5(sketch);
    }

    private setupEventListeners(): void {
        const startBtn = document.getElementById('startBtn') as HTMLButtonElement;
        const nextGenBtn = document.getElementById('nextGenBtn') as HTMLButtonElement;
        const resetBtn = document.getElementById('resetBtn') as HTMLButtonElement;

        if (startBtn) {
            startBtn.addEventListener('click', () => this.toggleSimulation());
        }

        if (nextGenBtn) {
            nextGenBtn.addEventListener('click', () => this.nextGeneration());
        }

        if (resetBtn) {
            resetBtn.addEventListener('click', () => this.resetSimulation());
        }
    }

    private generateTrack(): void {
        const width = Math.floor(this.p5Instance.width / this.state.trackResolution);
        const height = Math.floor(this.p5Instance.height / this.state.trackResolution);
        
        // Initialize track map
        this.state.trackMap = Array(width).fill(null).map(() => Array(height).fill(1));
        
        // Create simple oval track for now
        const centerX = width / 2;
        const centerY = height / 2;
        const outerRadiusX = width * 0.4;
        const outerRadiusY = height * 0.35;
        const innerRadiusX = width * 0.25;
        const innerRadiusY = height * 0.2;

        for (let x = 0; x < width; x++) {
            for (let y = 0; y < height; y++) {
                const dx = x - centerX;
                const dy = y - centerY;
                const distanceOuter = (dx * dx) / (outerRadiusX * outerRadiusX) + (dy * dy) / (outerRadiusY * outerRadiusY);
                const distanceInner = (dx * dx) / (innerRadiusX * innerRadiusX) + (dy * dy) / (innerRadiusY * innerRadiusY);
                
                // Track is where we're inside outer boundary but outside inner boundary
                if (distanceOuter <= 1 && distanceInner >= 1) {
                    this.state.trackMap[x][y] = 1; // Track
                } else {
                    this.state.trackMap[x][y] = 0; // Wall
                }
            }
        }
    }

    private initializePopulation(): void {
        this.state.cars = [];
        const startX = this.p5Instance.width * 0.7; // Start on the right side of track
        const startY = this.p5Instance.height * 0.5;
        const startDir = Math.PI; // Facing left

        for (let i = 0; i < this.config.populationSize; i++) {
            const car = new Car(startX, startY, startDir, this.config.carConfig, this.p5Instance);
            car.generation = this.state.generation;
            this.state.cars.push(car);
        }
    }

    private update(deltaTime: number): void {
        if (!this.state.isRunning) return;

        this.state.currentTime += deltaTime;

        // Update all alive cars
        const aliveCars = this.state.cars.filter(car => car.isAlive);
        
        for (const car of aliveCars) {
            car.think(this.state.trackMap, this.state.trackResolution, deltaTime);
            car.update(deltaTime, this.state.trackMap, this.state.trackResolution, this.p5Instance);
        }

        // Check if generation should end
        if (aliveCars.length === 0 || this.state.currentTime >= this.config.generationTime) {
            this.nextGeneration();
        }

        this.updateUI();
    }

    private render(): void {
        this.p5Instance.background(10);
        
        // Draw track
        this.drawTrack();
        
        // Draw cars
        for (const car of this.state.cars) {
            if (car.isAlive) {
                car.show(this.p5Instance, this.carSprite, this.state.showInputs);
            }
        }

        // Draw UI overlay
        this.drawUI();
    }

    private drawTrack(): void {
        this.p5Instance.noStroke();
        
        for (let x = 0; x < this.state.trackMap.length; x++) {
            for (let y = 0; y < this.state.trackMap[x].length; y++) {
                if (this.state.trackMap[x][y] === 1) {
                    this.p5Instance.fill(60, 60, 60); // Track color
                } else {
                    this.p5Instance.fill(20, 100, 20); // Grass/wall color
                }
                
                this.p5Instance.rect(
                    x * this.state.trackResolution, 
                    y * this.state.trackResolution,
                    this.state.trackResolution, 
                    this.state.trackResolution
                );
            }
        }
    }

    private drawUI(): void {
        // Status text
        this.p5Instance.fill(255);
        this.p5Instance.textSize(16);
        this.p5Instance.text(`Generation: ${this.state.generation}`, 10, 30);
        this.p5Instance.text(`Cars Alive: ${this.state.cars.filter(c => c.isAlive).length}`, 10, 50);
        this.p5Instance.text(`Time: ${(this.state.currentTime / 1000).toFixed(1)}s`, 10, 70);
        
        if (this.state.showInputs) {
            this.p5Instance.text('Sensors ON (press S to toggle)', 10, 90);
        }
    }

    private updateUI(): void {
        // Update best fitness
        const currentBest = Math.max(...this.state.cars.map(car => car.calculateFitness()));
        if (currentBest > this.state.bestFitness) {
            this.state.bestFitness = currentBest;
        }

        // Update HTML elements
        const generationEl = document.getElementById('generation');
        const bestFitnessEl = document.getElementById('bestFitness');
        const populationEl = document.getElementById('population');

        if (generationEl) generationEl.textContent = this.state.generation.toString();
        if (bestFitnessEl) bestFitnessEl.textContent = Math.round(this.state.bestFitness).toString();
        if (populationEl) populationEl.textContent = this.state.cars.filter(c => c.isAlive).length.toString();
    }

    private toggleSimulation(): void {
        this.state.isRunning = !this.state.isRunning;
        const startBtn = document.getElementById('startBtn') as HTMLButtonElement;
        if (startBtn) {
            startBtn.textContent = this.state.isRunning ? 'Pause' : 'Start Simulation';
        }
    }

    private nextGeneration(): void {
        // Calculate fitness for all cars
        this.state.cars.forEach(car => car.calculateFitness());
        
        // Sort by fitness
        this.state.cars.sort((a, b) => b.brain.fitness - a.brain.fitness);
        
        // Keep top 20% as parents
        const numParents = Math.floor(this.config.populationSize * 0.2);
        const parents = this.state.cars.slice(0, numParents);
        
        // Create new generation
        const newCars: Car[] = [];
        const startX = this.p5Instance.width * 0.7;
        const startY = this.p5Instance.height * 0.5;
        const startDir = Math.PI;

        // Keep elite (top 10%)
        const numElite = Math.floor(this.config.populationSize * 0.1);
        for (let i = 0; i < numElite; i++) {
            const eliteCar = parents[i].copy(this.p5Instance);
            eliteCar.reset(startX, startY, startDir, this.p5Instance);
            newCars.push(eliteCar);
        }

        // Fill rest with offspring
        while (newCars.length < this.config.populationSize) {
            const parent1 = parents[Math.floor(Math.random() * parents.length)];
            const parent2 = parents[Math.floor(Math.random() * parents.length)];
            
            const offspring = breedCars(parent1, parent2, startX, startY, startDir, this.config.carConfig, this.p5Instance);
            offspring.generation = this.state.generation + 1;
            
            // Mutate some offspring
            if (Math.random() < this.config.mutationRate) {
                offspring.mutate();
            }
            
            newCars.push(offspring);
        }

        this.state.cars = newCars;
        this.state.generation++;
        this.state.currentTime = 0;
        
        console.log(`Generation ${this.state.generation}, Best fitness: ${this.state.bestFitness.toFixed(2)}`);
    }

    private resetSimulation(): void {
        this.state.generation = 1;
        this.state.bestFitness = 0;
        this.state.currentTime = 0;
        this.state.isRunning = false;
        
        this.initializePopulation();
        
        const startBtn = document.getElementById('startBtn') as HTMLButtonElement;
        if (startBtn) {
            startBtn.textContent = 'Start Simulation';
        }
    }
}

// Initialize the simulation when DOM is loaded
document.addEventListener('DOMContentLoaded', () => {
    new SmartRaceSimulation();
});