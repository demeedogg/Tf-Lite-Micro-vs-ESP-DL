#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include <numeric>
#include <algorithm> // per std::min_element
#include <inttypes.h>
#include "esp_system.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_heap_caps.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
// Inclusione libreria ESP-DL
#include "dl_model_base.hpp"

static const char *TAG = "BENCHMARK-DL";

// ==================================================================================
// CONFIGURAZIONE UNIFICATA
// ==================================================================================
#define BENCHMARK_ITERATIONS  20
#define WARMUP_ROUNDS         10
// ==================================================================================

// Simboli generati dal linker (Assicurati che corrispondano al tuo CMakeLists.txt)
extern const uint8_t model_espdl_start[] asm("_binary_vgg_tiny_96_espdl_start");
extern const uint8_t model_espdl_end[]   asm("_binary_vgg_tiny_96_espdl_end");

// I modelli mobilenet_v2_0.35_96 sono stati generati con tflite e convertiti con tf2onnx, come anche mobilenetv1_0.25_96
// ma mobilenetv2 non viene convertito correttamente e da errori di runtime in esp-dl
// mentre mobilenetv1 non da errori. I modelli con input 224x224 non hanno problemi del genere e funzionano correttamente, 
// ma sono stati generati con pytorch, quindi il benchmark comparativo con tflite non regge molto bene.
// Avendoli allenati con pytorch non sono stati caricati i pesi di image_net, ma tanto con la quantizzazione fatta nel modo
// che ho fatto io si perde la precisone dei pesi a prescindere, quindi si potrebbe prendere in considerazione di usarli.

void print_chip_info() {
    esp_chip_info_t chip_info;
    uint32_t flash_size;
    esp_chip_info(&chip_info);
    esp_flash_get_size(NULL, &flash_size);

    printf("\n============================================================\n");
    printf("                  CHIP SPECIFICATIONS (ESP-DL)              \n");
    printf("============================================================\n");
    printf("Model             : %s\n", "ESP32-S3");
    printf("Cores             : %d\n", chip_info.cores);
    printf("CPU Frequency     : %d MHz\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("Flash Size        : %lu MB\n", flash_size / (1024 * 1024));
    printf("PSRAM Size        : %d MB\n", heap_caps_get_total_size(MALLOC_CAP_SPIRAM) / (1024 * 1024));
    printf("Internal RAM      : %d KB\n", heap_caps_get_total_size(MALLOC_CAP_INTERNAL) / 1024);
    printf("============================================================\n\n"); }

/**
 * @brief Funzione helper per eseguire il benchmark di una singola modalità
 */
void run_benchmark_session(dl::Model *model, dl::runtime_mode_t mode, const char *mode_name) {
    
    ESP_LOGI(TAG, "Inizio sessione per modalità: %s", mode_name);

    // 1. WARMUP
    // Eseguiamo un warmup specifico per questa modalità per scaldare cache e branch predictor
    for (int i = 0; i < WARMUP_ROUNDS; i++) {
        model->run(mode);
    }

    // 2. BENCHMARK
    std::vector<int64_t> times;
    times.reserve(BENCHMARK_ITERATIONS);

    for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
        int64_t start = esp_timer_get_time();
        
        // Eseguiamo SOLO la modalità richiesta
        model->run(mode);
        
        int64_t end = esp_timer_get_time();
        times.push_back(end - start);
        
        // Feed watchdog
        vTaskDelay(1); 
    }

    // 3. STATISTICHE
    int64_t sum = std::accumulate(times.begin(), times.end(), 0LL);
    int64_t min_t = *std::min_element(times.begin(), times.end());
    int64_t max_t = *std::max_element(times.begin(), times.end());
    double avg_t = (double)sum / BENCHMARK_ITERATIONS;

    // 4. OUTPUT
    printf("Mode: %s\n", mode_name); // Aggiunta riga per distinguere il caso
    printf("Iterations: %d\n", BENCHMARK_ITERATIONS);
    printf("Avg_Time_ms: %.2f\n", avg_t / 1000.0);
    printf("Min_Time_ms: %.2f\n", min_t / 1000.0);
    printf("Max_Time_ms: %.2f\n", max_t / 1000.0);
}

extern "C" void app_main(void) {
    print_chip_info();

    // 1. CARICAMENTO MODELLO
    dl::Model *model = new dl::Model((const char *)model_espdl_start,
                                    fbs::MODEL_LOCATION_IN_FLASH_RODATA,
                                    0, 
                                    dl::MEMORY_MANAGER_GREEDY, 
                                    nullptr, 
                                    true);
    
    // Stampa info input
    std::map<std::string, dl::TensorBase *> inputs = model->get_inputs();
    if (!inputs.empty()) {
        dl::TensorBase *input_tensor = inputs.begin()->second;
        std::vector<int> shape = input_tensor->get_shape();
        ESP_LOGI(TAG, "Model Loaded. Input Shape: [%d, %d, %d, %d]", 
                 shape.size() > 0 ? shape[0] : 0, 
                 shape.size() > 1 ? shape[1] : 0,
                 shape.size() > 2 ? shape[2] : 0,
                 shape.size() > 3 ? shape[3] : 0);
    } else {
        ESP_LOGE(TAG, "Errore: Nessun input trovato nel modello!");
    }

    //stampa specifiche del modello
    model->profile(true);

    // ==================================================================================
    // ESECUZIONE BENCHMARK SEQUENZIALE
    // ==================================================================================
    
    // Caso 1: RUNTIME_MODE_AUTO 
    //run_benchmark_session(model, dl::RUNTIME_MODE_AUTO, "AUTO");

    // Caso 2: RUNTIME_MODE_SINGLE_CORE 
    run_benchmark_session(model, dl::RUNTIME_MODE_SINGLE_CORE, "SINGLE_CORE");

    // Caso 3: RUNTIME_MODE_MULTI_CORE 
    run_benchmark_session(model, dl::RUNTIME_MODE_MULTI_CORE, "MULTI_CORE");

    delete model;
    ESP_LOGI(TAG, "Benchmark completato.");
}