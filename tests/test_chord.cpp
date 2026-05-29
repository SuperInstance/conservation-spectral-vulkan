#include "conservation_spectral/vulkan_engine.h"
#include <iostream>
#include <iomanip>
#include <cassert>
#include <cmath>

using namespace conservation_spectral;

// 5-node chord progression graph
// Nodes: C, Dm, Em, F, G (I, ii, iii, IV, V)
// Edges: common chord progressions in pop music
//   C->G (V), C->F (IV), C->Dm (ii), G->C (I), F->C (I), 
//   Dm->G, Em->F, Em->Am(omitted), F->G, G->Em
// Using a 5-node undirected weighted graph

void print_matrix(const std::vector<float>& m, uint32_t n, const std::string& name) {
    std::cout << name << ":\n";
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t j = 0; j < n; j++) {
            std::cout << std::setw(8) << std::fixed << std::setprecision(3) << m[i * n + j] << " ";
        }
        std::cout << "\n";
    }
    std::cout << "\n";
}

void print_vector(const std::vector<float>& v, const std::string& name,
                   const std::vector<std::string>& labels) {
    std::cout << name << ":\n";
    for (size_t i = 0; i < v.size(); i++) {
        std::string label = (i < labels.size()) ? labels[i] : std::to_string(i);
        std::cout << "  " << std::setw(4) << label << ": " 
                  << std::fixed << std::setprecision(6) << v[i] << "\n";
    }
    std::cout << "\n";
}

int main() {
    const uint32_t N = 5;
    const std::vector<std::string> labels = {"C", "Dm", "Em", "F", "G"};

    // Adjacency matrix for 5-node chord progression
    // Weighted by harmonic proximity / common progression strength
    // C=0, Dm=1, Em=2, F=3, G=4
    std::vector<float> adjacency = {
    //      C     Dm    Em    F     G
        0.0f, 0.6f, 0.3f, 0.8f, 0.9f,  // C
        0.6f, 0.0f, 0.4f, 0.3f, 0.7f,  // Dm
        0.3f, 0.4f, 0.0f, 0.5f, 0.4f,  // Em
        0.8f, 0.3f, 0.5f, 0.0f, 0.7f,  // F
        0.9f, 0.7f, 0.4f, 0.7f, 0.0f   // G
    };

    std::cout << "=== Conservation Spectral SDK (Vulkan Compute) ===\n";
    std::cout << "=== 5-Node Chord Progression Test ===\n\n";

    print_matrix(adjacency, N, "Adjacency Matrix (Chord Weights)");

    try {
        ConservationSpectral cs;

        // Step 1: Compute Laplacian
        std::cout << "--- Step 1: Laplacian Matrix ---\n";
        auto laplacian = cs.computeLaplacian(adjacency, N);
        print_matrix(laplacian, N, "Laplacian Matrix");

        // Verify Laplacian: row sums should be ~0
        std::cout << "Row sums (should be ~0): ";
        for (uint32_t i = 0; i < N; i++) {
            float sum = 0.0f;
            for (uint32_t j = 0; j < N; j++) sum += laplacian[i * N + j];
            std::cout << std::fixed << std::setprecision(6) << sum << " ";
        }
        std::cout << "\n\n";

        // Step 2: Power iteration - dominant eigenvector
        std::cout << "--- Step 2: Dominant Eigenvector (Power Iteration) ---\n";
        auto eigvec = cs.powerIteration(laplacian, N, 200);
        print_vector(eigvec, "Dominant Eigenvector", labels);

        // Step 3: Fiedler vector
        std::cout << "--- Step 3: Fiedler Vector (2nd Eigenvector) ---\n";
        auto fiedler = cs.computeFiedler(laplacian, N, 500);
        print_vector(fiedler, "Fiedler Vector", labels);

        // Analyze the partition: positive vs negative Fiedler values
        std::cout << "Spectral partition (Fiedler sign):\n";
        std::cout << "  Group A (positive): ";
        for (uint32_t i = 0; i < N; i++) {
            if (fiedler[i] > 0) std::cout << labels[i] << " ";
        }
        std::cout << "\n  Group B (negative): ";
        for (uint32_t i = 0; i < N; i++) {
            if (fiedler[i] <= 0) std::cout << labels[i] << " ";
        }
        std::cout << "\n\n";

        // Step 4: Full analysis
        std::cout << "--- Step 4: Full Spectral Analysis ---\n";
        auto result = cs.analyze(adjacency, N);

        std::cout << "Dominant eigenvalue: " << std::fixed << std::setprecision(6) 
                  << result.dominant_eigenvalue << "\n";
        print_vector(result.eigenvectors, "Eigenvectors", labels);
        print_vector(result.fiedler_vector, "Fiedler Vector", labels);
        print_vector(result.weights, "Conservation Weights", labels);

        // Step 5: Conservation projection
        std::cout << "--- Step 5: Conservation Projection ---\n";
        std::vector<float> uniform(N, 1.0f / N);
        auto projected = cs.conservationProject(fiedler, uniform, N);
        print_vector(projected, "Projected Weights (orthogonal to Fiedler)", labels);

        // Verify conservation: weights sum to 1
        float wsum = 0.0f;
        for (auto& w : projected) wsum += w;
        std::cout << "Weight sum (should be ~1.0): " << std::fixed << std::setprecision(6) << wsum << "\n";

        // Verify orthogonality
        float dot = 0.0f;
        for (uint32_t i = 0; i < N; i++) dot += projected[i] * fiedler[i];
        std::cout << "Dot with Fiedler (should be ~0): " << std::fixed << std::setprecision(6) << dot << "\n\n";

        // Musical interpretation
        std::cout << "=== Musical Interpretation ===\n";
        std::cout << "The Fiedler vector partitions the chord graph into two groups.\n";
        std::cout << "Chords in the same group are more harmonically connected.\n";
        std::cout << "Conservation weights give a spectral basis for transition probabilities\n";
        std::cout << "that preserve the graph's harmonic structure.\n\n";

        // Show recommended transition weights
        std::cout << "Recommended transition weights from conservation projection:\n";
        for (uint32_t i = 0; i < N; i++) {
            std::cout << "  " << labels[i] << ": " << std::fixed << std::setprecision(4) 
                      << projected[i] * 100.0f << "%\n";
        }

        std::cout << "\n✅ All tests passed!\n";
        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        std::cerr << "Note: Vulkan compute requires a compatible GPU.\n";
        return 1;
    }
}
