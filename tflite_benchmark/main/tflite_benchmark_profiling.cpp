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

// TFLite Includes
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_profiler.h"
// FIX COMPILAZIONE: Necessario per TF_LITE_REMOVE_VIRTUAL_DELETE
#include "tensorflow/lite/micro/compatibility.h" 

// Il nostro modello
#include "resnet_tiny.h"

static const char *TAG = "TFLITE_BENCH";

// ==================================================================================
// CONFIGURAZIONE
// ==================================================================================
#define BENCHMARK_ITERATIONS  20
#define WARMUP_ROUNDS         10
const int kTensorArenaSize = 1024 * 1024; 
// ==================================================================================

// Pointer all'arena (allocata in PSRAM)
uint8_t* tensor_arena = nullptr;

// ==================================================================================
// CLASSE PROFILER CUSTOM (Fixata)
// ==================================================================================
class CustomTableProfiler : public tflite::MicroProfiler {
public:
    CustomTableProfiler() = default;
    
    // FIX ERRORE DISTRUTTORE: Disabilita il delete virtuale come richiesto da TFLite
    TF_LITE_REMOVE_VIRTUAL_DELETE 

    uint32_t BeginEvent(const char* tag) override {
        return (uint32_t)esp_timer_get_time(); 
    }

    void EndEvent(uint32_t event_handle) override {
        uint32_t end_time = (uint32_t)esp_timer_get_time();
        uint32_t duration = end_time - event_handle;
        
        // FIX WARNING: Usiamo la variabile duration
        // Stampiamo solo se necessario, altrimenti inquina troppo il log
        // printf("I (TFLite) [Prof]: Op took %lu us\n", (unsigned long)duration);
    }
};

// ==================================================================================
// UTILS
// ==================================================================================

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
    printf("CPU Frequency     : %d MHz\n", CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ);
    printf("Flash Size        : %lu MB\n", flash_size / (1024 * 1024));
    printf("PSRAM Size        : %d MB\n", heap_caps_get_total_size(MALLOC_CAP_SPIRAM) / (1024 * 1024));
    printf("============================================================\n\n");
}

void print_memory_summary(tflite::MicroInterpreter* interpreter) {
    size_t used_bytes = interpreter->arena_used_bytes();
    printf("\nI (000) TFLite: +----------------+--------------+----------+-------------+\n");
    printf("I (000) TFLite: |                  memory summary (Approximated)             |\n");
    printf("I (000) TFLite: +----------------+--------------+----------+-------------+\n");
    printf("I (000) TFLite: | Type           | Used Bytes   | KB       | %% of Arena  |\n");
    printf("I (000) TFLite: +----------------+--------------+----------+-------------+\n");
    printf("I (000) TFLite: | Tensor Arena   | %-12d | %-8.2f | %-11.2f |\n", 
           used_bytes, (float)used_bytes/1024.0, (float)used_bytes/kTensorArenaSize*100.0);
    printf("I (000) TFLite: | Arena Size     | %-12d | %-8.2f | 100.00      |\n", 
           kTensorArenaSize, (float)kTensorArenaSize/1024.0);
    printf("I (000) TFLite: +----------------+--------------+----------+-------------+\n");
}

// ==================================================================================
// MAIN BENCHMARK TASK (Gira con Stack Grande)
// ==================================================================================
void tf_benchmark_task(void *pvParameters) {
    print_chip_info();
    tflite::InitializeTarget();

    // 1. ALLOCAZIONE ARENA (PSRAM)
    tensor_arena = (uint8_t*)heap_caps_malloc(kTensorArenaSize, MALLOC_CAP_SPIRAM);
    if (!tensor_arena) {
        ESP_LOGE(TAG, "FATAL: Impossibile allocare tensor arena in PSRAM!");
        vTaskDelete(NULL); // Uccide il task se fallisce
        return;
    }
    
    // 2. SETUP MODELLO
    const tflite::Model* model = tflite::GetModel(resnet_tiny_tflite); 
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        ESP_LOGE(TAG, "Schema version mismatch!");
        vTaskDelete(NULL);
        return;
    }
    
    // Resolver statico o stack del task (ora abbiamo spazio)
    static tflite::MicroMutableOpResolver<20> resolver;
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

    // 3. SETUP PROFILER
    // Instanziamo qui. Ora siamo sicuri perché lo stack del task è grande.
    CustomTableProfiler profiler;

    static tflite::MicroInterpreter interpreter(
        model, resolver, tensor_arena, kTensorArenaSize, nullptr, &profiler);

    if (interpreter.AllocateTensors() != kTfLiteOk) {
        ESP_LOGE(TAG, "AllocateTensors failed!");
        vTaskDelete(NULL);
        return;
    }

    print_memory_summary(&interpreter);

    // 4. WARMUP
    ESP_LOGI(TAG, "Warming up (%d rounds)...", WARMUP_ROUNDS);
    for (int i = 0; i < WARMUP_ROUNDS; i++) {
        interpreter.Invoke();
    }

    // 5. BENCHMARK
    ESP_LOGI(TAG, "Running Benchmark (%d iterations)...", BENCHMARK_ITERATIONS);
    std::vector<int64_t> times;
    times.reserve(BENCHMARK_ITERATIONS);

    for (int i = 0; i < BENCHMARK_ITERATIONS; i++) {
        int64_t start = esp_timer_get_time();
        interpreter.Invoke();
        int64_t end = esp_timer_get_time();
        times.push_back(end - start);
        // Piccolo delay per non far scattare il watchdog se l'inferenza è lunghissima
        vTaskDelay(pdMS_TO_TICKS(10)); 
    }

    // 6. PROFILAZIONE DETTAGLIATA
    printf("\n");
    printf("I (000) TFLite: +----------------------------------+-------------------+----------+\n");
    printf("I (000) TFLite: |                          module summary (Per-Op)            |\n");
    printf("I (000) TFLite: +----------------------------------+-------------------+----------+\n");
    printf("I (000) TFLite: | Name (Tag)                       | Type              | Latency  |\n");
    printf("I (000) TFLite: +----------------------------------+-------------------+----------+\n");
    
    // TFLite Micro usa DebugLog per stampare. Vedrai l'output nel monitor.
    int64_t start_prof = esp_timer_get_time();
    interpreter.Invoke();
    int64_t total_prof = esp_timer_get_time() - start_prof;

    printf("I (000) TFLite: +----------------------------------+-------------------+----------+\n");
    printf("I (000) TFLite: | TOTAL INFERENCE                  | Model             | %lld us |\n", total_prof);
    printf("I (000) TFLite: +----------------------------------+-------------------+----------+\n");

    // 7. STATISTICHE
    int64_t sum = std::accumulate(times.begin(), times.end(), 0LL);
    double avg_t = (double)sum / BENCHMARK_ITERATIONS;
    double fps = 1000.0 / (avg_t / 1000.0);

    printf("\nBENCHMARK_START\n");
    printf("Backend: TFLite_Micro\n");
    printf("Model_Arena_Used_Bytes: %d\n", interpreter.arena_used_bytes());
    printf("Avg_Time_ms: %.2f\n", avg_t / 1000.0);
    printf("FPS: %.2f\n", fps);
    printf("BENCHMARK_END\n");

    // Finito. Killiamo il task.
    vTaskDelete(NULL);
}

// ==================================================================================
// APP MAIN
// ==================================================================================
extern "C" void app_main(void) {
    // Creiamo un task dedicato con 32KB di Stack (molto più sicuro dei 4KB di default)
    // Priority 5 (media)
    xTaskCreate(tf_benchmark_task, "tf_bench", 32 * 1024, NULL, 5, NULL);
}