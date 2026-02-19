#include <stdio.h>
#include <vector>
#include <numeric>
#include <algorithm>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_timer.h"
#include "esp_log.h"
#include "esp_heap_caps.h"
#include "esp_chip_info.h"
#include "esp_flash.h"
#include "hal/cpu_hal.h"
// --- AGGIUNTA FONDAMENTALE PER LEGGERE IL MENUCONFIG ---
#include "sdkconfig.h"

// TFLite Includes
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Il nostro modello
#include "vgg_tiny.h"

static const char *TAG = "TFLITE_BENCH";

// ==================================================================================
// CONFIGURAZIONE 
// ==================================================================================
#define BENCHMARK_ITERATIONS  20
#define WARMUP_ROUNDS         10
const int kTensorArenaSize = 1024 * 1024; 
// ==================================================================================

uint8_t* tensor_arena;

void print_chip_info() {
    esp_chip_info_t chip_info;
    uint32_t flash_size;
    esp_chip_info(&chip_info);
    esp_flash_get_size(NULL, &flash_size);

    printf("\n============================================================\n");
    printf("                  CHIP SPECIFICATIONS (TFLite)              \n");
    printf("============================================================\n");
    printf("Model             : %s\n", "ESP32-S3");
    printf("Cores             : %d\n", chip_info.cores);
    // Usa la macro di configurazione per la frequenza
    printf("CPU Frequency     : %d MHz\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("Flash Size        : %lu MB\n", flash_size / (1024 * 1024));
    printf("PSRAM Size        : %d MB\n", heap_caps_get_total_size(MALLOC_CAP_SPIRAM) / (1024 * 1024));
    printf("Internal RAM      : %d KB\n", heap_caps_get_total_size(MALLOC_CAP_INTERNAL) / 1024);
    printf("============================================================\n\n");
}

void print_acceleration_info() {
    printf("\n============================================================\n");
    printf("                  ACCELERATION STATUS                       \n");
    printf("============================================================\n");
    
    // Controlla se la macro CONFIG_ESP_NN è definita nel menuconfig
    #if defined(CONFIG_ESP_NN)
        printf("ESP-NN Optimization   : ENABLED (ON)\n");
        printf("Details               : Optimized Hardware Kernels Active\n");
        
        // Controllo aggiuntivo specifico per S3 (opzionale, dipende dalla versione IDF)
        #if defined(CONFIG_ESP32S3_SPIRAM_SUPPORT) || defined(CONFIG_IDF_TARGET_ESP32S3)
            printf("Architecture          : ESP32-S3 Vector Instructions (Simd)\n");
        #endif

    #else
        printf("ESP-NN Optimization   : DISABLED (OFF)\n");
        printf("Details               : Using Generic Reference Kernels (Slow)\n");
        printf("Action                : Enable 'ESP-NN' in menuconfig for speedup\n");
    #endif

    printf("============================================================\n\n");
}

void print_tflite_memory_profile(tflite::MicroInterpreter* interpreter) {
    printf("\n============================================================\n");
    printf("                  TFLITE MEMORY PROFILE                     \n");
    printf("============================================================\n");

    // Questa è la metrica CHIAVE per il confronto con ESP-DL (Peak RAM).
    // Indica quanti byte dell'arena sono stati effettivamente usati per i tensori.
    size_t used_bytes = interpreter->arena_used_bytes();
    
    printf("Tensor Arena Size     : %d bytes\n", kTensorArenaSize);
    printf("Arena Actual Usage    : %d bytes (%.2f%%)\n", used_bytes, (float)used_bytes / kTensorArenaSize * 100.0f);
    printf("Arena Headroom        : %d bytes (Unused/Wasted)\n", kTensorArenaSize - used_bytes);
    printf("============================================================\n\n");
}

extern "C" void app_main(void) {
    print_chip_info();

    // print_acceleration_info();

    tflite::InitializeTarget();

    // Monitoraggio Heap iniziale
    size_t start_free_spiram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);

    // 1. ALLOCAZIONE ARENA
    tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM);
    if (!tensor_arena) {
        ESP_LOGE(TAG, "Impossibile allocare tensor arena in PSRAM!");
        return;
    }
    
    // 2. SETUP TFLITE
    const tflite::Model* model = tflite::GetModel(vgg_tiny_96_int8_tflite); 
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Schema version mismatch!");
        return;
    }
    
    static tflite::MicroMutableOpResolver<30> resolver;
    resolver.AddConv2D();
    resolver.AddDepthwiseConv2D();
    resolver.AddAveragePool2D();
    resolver.AddMaxPool2D(); 
    resolver.AddSoftmax();
    resolver.AddReshape();
    resolver.AddAdd();
    resolver.AddSub();
    resolver.AddMul();
    resolver.AddMean();
    resolver.AddQuantize();
    resolver.AddDequantize();
    resolver.AddPad();
    resolver.AddConcatenation(); 
    resolver.AddSplit();
    resolver.AddFullyConnected();
    resolver.AddShape();
    resolver.AddStridedSlice();
    resolver.AddPack();
    resolver.AddTransposeConv();
    resolver.AddLogistic();
    resolver.AddResizeNearestNeighbor();

    static tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, kTensorArenaSize);

    if (interpreter.AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed!");
        return;
    }

    // --- PROFILO MEMORIA ---
    print_tflite_memory_profile(&interpreter);
    // -----------------------

    // 3. WARMUP
    ESP_LOGI(TAG, "Warming up (%d rounds)...", WARMUP_ROUNDS);
    for (int i = 0; i < WARMUP_ROUNDS; i++) {
        if (interpreter.Invoke() != kTfLiteOk) {
             ESP_LOGE(TAG, "Warmup invoke failed!");
        }
    }

    // 4. BENCHMARK
    ESP_LOGI(TAG, "Running Benchmark (%d iterations)...", BENCHMARK_ITERATIONS);
    std::vector<int64_t> times;
    times.reserve(BENCHMARK_ITERATIONS);

    // Rimossi start_total/end_total inutilizzati per evitare warning
    for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
        int64_t start = esp_timer_get_time();
        interpreter.Invoke();
        int64_t end = esp_timer_get_time();
        times.push_back(end - start);
        vTaskDelay(1); 
    }

    // Calcolo utilizzo reale sistema
    size_t end_free_spiram = heap_caps_get_free_size(MALLOC_CAP_SPIRAM);
    size_t total_spiram_consumed = start_free_spiram - end_free_spiram;

    // 5. STATISTICHE
    int64_t sum = std::accumulate(times.begin(), times.end(), 0LL);
    int64_t min_t = *std::min_element(times.begin(), times.end());
    int64_t max_t = *std::max_element(times.begin(), times.end());
    double avg_t = (double)sum / BENCHMARK_ITERATIONS;
    double fps = 1000.0 / (avg_t / 1000.0);

    printf("BENCHMARK_START\n");
    printf("Backend: TFLite_Micro\n");

    // --- AGGIUNTA LOG NEI DATI CSV-STYLE (Opzionale, utile per parsing) ---
    // #if defined(CONFIG_ESP_NN)
    // printf("ESP_NN_Active: 1\n");
    // #else
    // printf("ESP_NN_Active: 0\n");
    // #endif
    // // ------

    // Questo è il dato pulito che cercavi
    printf("Model_Arena_Used_Bytes: %d\n", interpreter.arena_used_bytes());
    printf("System_SPIRAM_Used_KB: %d\n", total_spiram_consumed / 1024);
    printf("Numero di cicli: %d\n", BENCHMARK_ITERATIONS);
    printf("Numero di cicli riscaldamento: %d\n", WARMUP_ROUNDS);
    printf("Avg_Time_ms: %.2f\n", avg_t / 1000.0);
    printf("Min_Time_ms: %.2f\n", min_t / 1000.0);
    printf("Max_Time_ms: %.2f\n", max_t / 1000.0);
    printf("FPS: %.2f\n", fps);
    printf("BENCHMARK_END\n");
}