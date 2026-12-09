#include <android/log.h>
#include <jni.h>
#include <iomanip>
#include <cmath>
#include <string>
#include <vector>
#include <sstream>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <unistd.h>
#include <sampling.h>

#include "logging.h"
#include "chat.h"
#include "common.h"
#include "llama.h"

template<class T>
static std::string join(const std::vector<T> &values, const std::string &delim) {
    std::ostringstream str;
    for (size_t i = 0; i < values.size(); i++) {
        str << values[i];
        if (i < values.size() - 1) { str << delim; }
    }
    return str.str();
}

/**
 * LLama resources: context, model, batch and sampler
 */
constexpr int   N_THREADS_MIN           = 2;
constexpr int   N_THREADS_MAX           = 4;
constexpr int   N_THREADS_HEADROOM      = 2;

constexpr int   DEFAULT_CONTEXT_SIZE    = 8192;
constexpr int   MIN_CONTEXT_SIZE        = 1024;
constexpr int   OVERFLOW_HEADROOM       = 4;
constexpr int   BATCH_SIZE              = 512;
constexpr int   PROMPT_HEAD_KEEP        = 4;
constexpr int   LOOP_MAX_PERIOD         = 64;
constexpr float DEFAULT_SAMPLER_TEMP    = 0.7f;

static llama_model                      * g_model     = nullptr;
static llama_context                    * g_context   = nullptr;
static common_batch                       g_batch;
static common_chat_templates_ptr          g_chat_templates;
static common_sampler                   * g_sampler   = nullptr;
static int                                g_n_ctx     = 0;

// ==== BEGIN HELPERS (text encoding + loop detection) ====

/**
 * Text helpers.
 *
 * JNI's GetStringUTFChars / NewStringUTF use "modified UTF-8", which cannot represent emoji
 * (4-byte characters) correctly: input gets mangled and, with CheckJNI on (debuggable apps),
 * output aborts the app. So we always go through UTF-16 (GetStringChars / NewString) instead.
 */
static void append_utf8(std::string &out, uint32_t cp) {
    if (cp < 0x80) {
        out += (char) cp;
    } else if (cp < 0x800) {
        out += (char) (0xC0 | (cp >> 6));
        out += (char) (0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += (char) (0xE0 | (cp >> 12));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    } else {
        out += (char) (0xF0 | (cp >> 18));
        out += (char) (0x80 | ((cp >> 12) & 0x3F));
        out += (char) (0x80 | ((cp >> 6) & 0x3F));
        out += (char) (0x80 | (cp & 0x3F));
    }
}

// Decode UTF-8 into code points. Invalid bytes become U+FFFD instead of breaking the output.
static std::vector<uint32_t> decode_utf8_lossy(const std::string &s) {
    static const uint32_t MIN_FOR_LEN[5] = {0, 0, 0x80, 0x800, 0x10000};
    std::vector<uint32_t> out;
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = (unsigned char) s[i];
        uint32_t cp;
        size_t len;
        if (c < 0x80) {
            out.push_back(c);
            i++;
            continue;
        } else if ((c & 0xE0) == 0xC0) {
            cp = c & 0x1F; len = 2;
        } else if ((c & 0xF0) == 0xE0) {
            cp = c & 0x0F; len = 3;
        } else if ((c & 0xF8) == 0xF0) {
            cp = c & 0x07; len = 4;
        } else {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        if (i + len > n) {
            out.push_back(0xFFFD);
            break;
        }
        bool ok = true;
        for (size_t k = 1; k < len; k++) {
            const unsigned char cc = (unsigned char) s[i + k];
            if ((cc & 0xC0) != 0x80) { ok = false; break; }
            cp = (cp << 6) | (cc & 0x3F);
        }
        if (!ok) {
            out.push_back(0xFFFD);
            i++;
            continue;
        }
        if (cp < MIN_FOR_LEN[len] || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) {
            cp = 0xFFFD;
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

static std::string sanitize_utf8(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (uint32_t cp : decode_utf8_lossy(s)) { append_utf8(out, cp); }
    return out;
}

static std::u16string to_utf16(const std::vector<uint32_t> &cps) {
    std::u16string out;
    out.reserve(cps.size());
    for (uint32_t cp : cps) {
        if (cp >= 0x10000) {
            cp -= 0x10000;
            out += (char16_t) (0xD800 + (cp >> 10));
            out += (char16_t) (0xDC00 + (cp & 0x3FF));
        } else {
            out += (char16_t) cp;
        }
    }
    return out;
}

// Length of the prefix of `s` that does not end in the middle of a multi-byte character.
static size_t utf8_complete_prefix_len(const std::string &s) {
    const size_t n = s.size();
    for (size_t back = 1; back <= 3 && back <= n; back++) {
        const unsigned char c = (unsigned char) s[n - back];
        if ((c & 0xC0) == 0x80) { continue; }          // continuation byte: keep looking back
        size_t need;
        if ((c & 0xE0) == 0xC0)      { need = 2; }
        else if ((c & 0xF0) == 0xE0) { need = 3; }
        else if ((c & 0xF8) == 0xF0) { need = 4; }
        else                         { return n; }     // ASCII / invalid lead: nothing pending
        return need > back ? n - back : n;
    }
    return n;
}

/**
 * Loop guard (last line of defence against a model stuck repeating itself).
 *
 * Returns how many trailing tokens should be dropped (keeping one copy of the repeated block),
 * or 0 if the generation is not looping. Short patterns need many repetitions to count as a loop
 * (so tables and separators are safe); long patterns only need three.
 */
static int loop_required_reps(int period) {
    if (period >= 8) { return 3; }
    if (period >= 4) { return 12; }
    return 32;
}

static int find_loop_excess(const std::vector<llama_token> &t) {
    const int n = (int) t.size();
    for (int p = 1; p <= LOOP_MAX_PERIOD; p++) {
        const int reps = loop_required_reps(p);
        if (n < p * reps) { continue; }
        bool periodic = true;
        for (int i = n - p * (reps - 1); i < n; i++) {
            if (t[i] != t[i - p]) { periodic = false; break; }
        }
        if (!periodic) { continue; }

        // If the repeated block is itself made of a smaller repeating pattern (e.g. "- - - -"),
        // that smaller pattern has its own, stricter requirement and was already checked.
        bool smaller_pattern = false;
        for (int q = 1; q < p && !smaller_pattern; q++) {
            if (p % q != 0) { continue; }
            smaller_pattern = true;
            for (int i = n - p + q; i < n; i++) {
                if (t[i] != t[i - q]) { smaller_pattern = false; break; }
            }
        }
        if (smaller_pattern) { continue; }

        return p * (reps - 1);
    }
    return 0;
}

// ==== END HELPERS ====

static std::string jstring_to_utf8(JNIEnv *env, jstring js) {
    std::string out;
    if (!js) { return out; }
    const jsize len = env->GetStringLength(js);
    const jchar *chars = env->GetStringChars(js, nullptr);
    if (!chars) { return out; }
    out.reserve((size_t) len);
    for (jsize i = 0; i < len; i++) {
        uint32_t cp = chars[i];
        if (cp >= 0xD800 && cp <= 0xDBFF && i + 1 < len && chars[i + 1] >= 0xDC00 && chars[i + 1] <= 0xDFFF) {
            cp = 0x10000 + ((cp - 0xD800) << 10) + (uint32_t) (chars[i + 1] - 0xDC00);
            i++;
        } else if (cp >= 0xD800 && cp <= 0xDFFF) {
            cp = 0xFFFD;
        }
        append_utf8(out, cp);
    }
    env->ReleaseStringChars(js, chars);
    return out;
}

static jstring utf8_to_jstring(JNIEnv *env, const std::string &utf8) {
    const std::u16string u16 = to_utf16(decode_utf8_lossy(utf8));
    return env->NewString(reinterpret_cast<const jchar *>(u16.data()), (jsize) u16.size());
}

/**
 * Completion loop's long-term states:
 * - chat management
 * - position tracking
 */
constexpr const char *ROLE_SYSTEM       = "system";
constexpr const char *ROLE_USER         = "user";
constexpr const char *ROLE_ASSISTANT    = "assistant";

static std::vector<common_chat_msg> chat_msgs;
static llama_pos system_prompt_position = 0;
static llama_pos current_position = 0;

/**
 * Completion loop's short-term states:
 * - stop generation position
 * - token chars caching
 * - current assistant message being generated
 */
static llama_pos stop_generation_position = 0;
static bool generation_active = false;
static std::string cached_token_chars;
static std::ostringstream assistant_ss;
static std::vector<llama_token> generated_tokens;
static std::vector<std::string> generated_pieces;

static void reset_long_term_states(const bool clear_kv_cache = true) {
    chat_msgs.clear();
    system_prompt_position = 0;
    current_position = 0;

    if (clear_kv_cache && g_context)
        llama_memory_clear(llama_get_memory(g_context), false);
}

static void reset_short_term_states() {
    stop_generation_position = 0;
    generation_active = false;
    cached_token_chars.clear();
    assistant_ss.str("");
    generated_tokens.clear();
    generated_pieces.clear();
}

static void release_context_resources() {
    reset_long_term_states(false);
    reset_short_term_states();
    if (g_sampler) { common_sampler_free(g_sampler); g_sampler = nullptr; }
    g_chat_templates.reset();
    g_batch = common_batch();
    if (g_context) { llama_free(g_context); g_context = nullptr; }
    g_n_ctx = 0;
}

static void release_resources() {
    release_context_resources();
    if (g_model) { llama_model_free(g_model); g_model = nullptr; }
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_init(JNIEnv *env, jobject /*unused*/, jstring nativeLibDir) {
    // Set llama log handler to Android
    llama_log_set(aichat_android_log_callback, nullptr);

    // Loading all CPU backend variants
    const std::string path_to_backend = jstring_to_utf8(env, nativeLibDir);
    LOGi("Loading backends from %s", path_to_backend.c_str());
    ggml_backend_load_all_from_path(path_to_backend.c_str());

    // Initialize backends
    llama_backend_init();
    LOGi("Backend initiated; Log handler set.");
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_load(JNIEnv *env, jobject, jstring jmodel_path) {
    // A previous model (if any) must not leak
    release_resources();

    llama_model_params model_params = llama_model_default_params();

    const std::string model_path = jstring_to_utf8(env, jmodel_path);
    LOGd("%s: Loading model from: \n%s\n", __func__, model_path.c_str());

    auto *model = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model) {
        return 1;
    }
    g_model = model;
    return 0;
}

/**
 * Rough size of the KV cache (K + V, f16) for a given context size. Only used to choose
 * a context size that fits in the phone's memory, so an estimate is enough.
 */
static long estimate_kv_mb(llama_model *model, const int n_ctx) {
    const long n_layer   = llama_model_n_layer(model);
    const long n_head    = llama_model_n_head(model);
    const long n_head_kv = llama_model_n_head_kv(model);
    const long n_embd    = llama_model_n_embd(model);
    if (n_layer <= 0 || n_head <= 0 || n_head_kv <= 0 || n_embd <= 0) { return 0; }
    const long head_dim = n_embd / n_head;
    const long bytes = 2L * n_layer * n_head_kv * head_dim * 2L * (long) n_ctx;
    return bytes / (1024L * 1024L);
}

static long read_mem_available_mb() {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) { return -1; }
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        long value = 0;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) { kb = value; break; }
    }
    fclose(f);
    return kb < 0 ? -1 : kb / 1024;
}

static llama_context *init_context(llama_model *model, int n_ctx = DEFAULT_CONTEXT_SIZE) {
    if (!model) {
        LOGe("%s: model cannot be null", __func__);
        return nullptr;
    }

    // Multi-threading setup
    const int n_threads = std::max(N_THREADS_MIN, std::min(N_THREADS_MAX,
                                                     (int) sysconf(_SC_NPROCESSORS_ONLN) -
                                                     N_THREADS_HEADROOM));
    LOGi("%s: Using %d threads", __func__, n_threads);

    // Context parameters setup
    llama_context_params ctx_params = llama_context_default_params();
    const int trained_context_size = llama_model_n_ctx_train(model);
    if (trained_context_size > 0 && n_ctx > trained_context_size) {
        LOGw("%s: Model was trained with only %d context size! Limiting context to that.",
             __func__, trained_context_size);
        n_ctx = trained_context_size;
    }
    ctx_params.n_ctx = n_ctx;
    ctx_params.n_batch = BATCH_SIZE;
    ctx_params.n_ubatch = BATCH_SIZE;
    ctx_params.n_threads = n_threads;
    ctx_params.n_threads_batch = n_threads;
    auto *context = llama_init_from_model(model, ctx_params);
    if (context == nullptr) {
        LOGe("%s: llama_init_from_model() returned null)", __func__);
    }
    return context;
}

/**
 * Picks the biggest context (8192 down to 1024) whose KV cache fits comfortably in the free
 * memory, and falls back to smaller sizes if the allocation fails.
 */
static llama_context *init_context_auto(llama_model *model) {
    int n_ctx = DEFAULT_CONTEXT_SIZE;
    const long avail_mb = read_mem_available_mb();
    if (avail_mb > 0) {
        const long budget_mb = avail_mb / 3;
        while (n_ctx > MIN_CONTEXT_SIZE && estimate_kv_mb(model, n_ctx) > budget_mb) {
            n_ctx /= 2;
        }
        LOGi("%s: Available memory: %ld MB -> context size %d", __func__, avail_mb, n_ctx);
    }
    while (true) {
        auto *context = init_context(model, n_ctx);
        if (context || n_ctx <= MIN_CONTEXT_SIZE) { return context; }
        n_ctx /= 2;
    }
}

/**
 * Sampling setup. The old defaults (temp 0.3, no repetition penalty) make small models fall
 * into endless loops. These values are a safe general-purpose profile for small and big models:
 * - temperature / top-k / top-p / min-p: varied but coherent text
 * - repetition penalty over the last 256 tokens: discourages repeating words
 * - DRY: penalizes repeating whole phrases (the typical "loop")
 */
static common_sampler *new_sampler(float temp) {
    common_params_sampling sparams;
    sparams.temp               = temp;
    sparams.top_k              = 40;
    sparams.top_p              = 0.90f;
    sparams.min_p              = 0.05f;
    sparams.penalty_last_n     = 256;
    sparams.penalty_repeat     = 1.10f;
    sparams.dry_multiplier     = 0.8f;
    sparams.dry_base           = 1.75f;
    sparams.dry_allowed_length = 2;
    sparams.dry_penalty_last_n = 512;
    return common_sampler_init(g_model, sparams);
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_prepare(JNIEnv * /*env*/, jobject /*unused*/) {
    if (!g_model) {
        LOGe("%s: no model loaded", __func__);
        return 1;
    }
    // Calling prepare twice must not leak the previous context
    release_context_resources();

    auto *context = init_context_auto(g_model);
    if (!context) { return 1; }
    g_context = context;
    g_n_ctx = (int) llama_n_ctx(context);
    LOGi("%s: Context size: %d", __func__, g_n_ctx);
    g_batch = common_batch(context);
    g_chat_templates = common_chat_templates_init(g_model, "");
    g_sampler = new_sampler(DEFAULT_SAMPLER_TEMP);
    if (!g_sampler) {
        LOGe("%s: failed to create sampler", __func__);
        release_context_resources();
        return 1;
    }
    return 0;
}

static std::string get_backend() {
    std::vector<std::string> backends;
    for (size_t i = 0; i < ggml_backend_reg_count(); i++) {
        auto *reg = ggml_backend_reg_get(i);
        std::string name = ggml_backend_reg_name(reg);
        if (name != "CPU") {
            backends.push_back(ggml_backend_reg_name(reg));
        }
    }
    return backends.empty() ? "CPU" : join(backends, ",");
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_systemInfo(JNIEnv *env, jobject /*unused*/) {
    return env->NewStringUTF(llama_print_system_info());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_benchModel(JNIEnv *env, jobject /*unused*/, jint pp, jint tg,
                                                      jint pl, jint nr) {
    if (!g_model) {
        return env->NewStringUTF("No model loaded! Bench aborted.");
    }
    auto *context = init_context(g_model, pp);
    if (!context) {
        const auto *const err_msg = "Fail to init_context! Bench aborted.";
        LOGe("%s", err_msg);
        return env->NewStringUTF(err_msg);
    }

    auto pp_avg = 0.0;
    auto tg_avg = 0.0;
    auto pp_std = 0.0;
    auto tg_std = 0.0;

    const uint32_t n_ctx = llama_n_ctx(context);
    LOGi("n_ctx = %d", n_ctx);

    int i, j;
    int nri;
    for (nri = 0; nri < nr; nri++) {
        LOGi("Benchmark prompt processing (pp = %d)", pp);

        common_batch batch(context);

        const int n_tokens = pp;
        for (i = 0; i < n_tokens; i++) {
            batch.add(0, i, 0, false);
        }

        batch.set_output(batch.size() - 1, true);
        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp_start = ggml_time_us();
        if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOGe("llama_decode() failed during prompt processing");
        }
        const auto t_pp_end = ggml_time_us();

        // bench text generation

        LOGi("Benchmark text generation (tg = %d)", tg);

        llama_memory_clear(llama_get_memory(context), false);
        const auto t_tg_start = ggml_time_us();
        for (i = 0; i < tg; i++) {
            batch.clear();
            for (j = 0; j < pl; j++) {
                batch.add(0, i, j, true);
            }

            if (llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                LOGe("llama_decode() failed during text generation");
            }
        }
        const auto t_tg_end = ggml_time_us();

        llama_memory_clear(llama_get_memory(context), false);

        const auto t_pp = double(t_pp_end - t_pp_start) / 1000000.0;
        const auto t_tg = double(t_tg_end - t_tg_start) / 1000000.0;

        const auto speed_pp = double(pp) / t_pp;
        const auto speed_tg = double(pl * tg) / t_tg;

        pp_avg += speed_pp;
        tg_avg += speed_tg;

        pp_std += speed_pp * speed_pp;
        tg_std += speed_tg * speed_tg;

        LOGi("pp %f t/s, tg %f t/s", speed_pp, speed_tg);
    }

    llama_free(context);

    pp_avg /= double(nr);
    tg_avg /= double(nr);

    if (nr > 1) {
        pp_std = sqrt(pp_std / double(nr - 1) - pp_avg * pp_avg * double(nr) / double(nr - 1));
        tg_std = sqrt(tg_std / double(nr - 1) - tg_avg * tg_avg * double(nr) / double(nr - 1));
    } else {
        pp_std = 0;
        tg_std = 0;
    }

    char model_desc[128];
    llama_model_desc(g_model, model_desc, sizeof(model_desc));

    const auto model_size = double(llama_model_size(g_model)) / 1024.0 / 1024.0 / 1024.0;
    const auto model_n_params = double(llama_model_n_params(g_model)) / 1e9;

    const auto backend = get_backend();
    std::stringstream result;
    result << std::setprecision(3);
    result << "| model | size | params | backend | test | t/s |\n";
    result << "| --- | --- | --- | --- | --- | --- |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | pp " << pp << " | " << pp_avg << " ± " << pp_std << " |\n";
    result << "| " << model_desc << " | " << model_size << "GiB | " << model_n_params << "B | "
           << backend << " | tg " << tg << " | " << tg_avg << " ± " << tg_std << " |\n";
    return env->NewStringUTF(result.str().c_str());
}

/**
 * Context shifting by discarding the older half of the tokens appended after the system prompt.
 * Returns false when nothing can be discarded (or the model's memory cannot be shifted).
 * NOTE: stop_generation_position must move together with the tokens, otherwise generation
 * would never reach its limit after a shift (infinite output).
 */
static bool shift_context() {
    auto mem = llama_get_memory(g_context);
    if (!llama_memory_can_shift(mem)) {
        LOGw("%s: This model's memory cannot be shifted", __func__);
        return false;
    }
    const int n_discard = (current_position - system_prompt_position) / 2;
    if (n_discard <= 0) {
        LOGw("%s: Nothing to discard", __func__);
        return false;
    }
    LOGi("%s: Discarding %d tokens", __func__, n_discard);
    llama_memory_seq_rm(mem, 0, system_prompt_position, system_prompt_position + n_discard);
    llama_memory_seq_add(mem, 0, system_prompt_position + n_discard, current_position, -n_discard);
    current_position -= n_discard;
    if (stop_generation_position > 0) {
        stop_generation_position = std::max(current_position, stop_generation_position - n_discard);
    }
    LOGi("%s: Context shifting done! Current position: %d", __func__, current_position);
    return true;
}

static std::string chat_add_and_format(const std::string &role, const std::string &content) {
    common_chat_msg new_msg;
    new_msg.role = role;
    new_msg.content = content;
    auto formatted = common_chat_format_single(
            g_chat_templates.get(), chat_msgs, new_msg, role == ROLE_USER, /* use_jinja */ false);
    chat_msgs.push_back(new_msg);
    // Privacy: never write the conversation text to the system log, only its size.
    LOGd("%s: Formatted and added %s message (%d bytes)", __func__, role.c_str(), (int) formatted.size());
    return formatted;
}

/**
 * Ends the assistant's turn so that the KV cache and the chat history stay consistent
 * (also when generation stopped because of the length limit or a detected loop).
 */
static void finish_turn(const std::string &text, const bool end_token_already_decoded) {
    generation_active = false;

    if (!end_token_already_decoded) {
        const llama_vocab *vocab = llama_model_get_vocab(g_model);
        llama_token end_token = llama_vocab_eot(vocab);
        if (end_token == LLAMA_TOKEN_NULL) { end_token = llama_vocab_eos(vocab); }
        if (end_token != LLAMA_TOKEN_NULL && current_position < g_n_ctx - 1) {
            g_batch.clear();
            g_batch.add(end_token, current_position, 0, false);
            if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) == 0) {
                current_position++;
            }
        }
    }

    if (common_chat_templates_was_explicit(g_chat_templates.get())) {
        chat_add_and_format(ROLE_ASSISTANT, text);
    }
}

static int decode_tokens_in_batches(
        llama_context *context,
        common_batch &batch,
        const llama_tokens &tokens,
        const bool compute_last_logit = false) {
    // Tokens are decoded at current_position, which advances as batches are processed
    const int n_total = (int) tokens.size();
    LOGd("%s: Decode %d tokens starting at position %d", __func__, n_total, (int) current_position);
    for (int i = 0; i < n_total; i += BATCH_SIZE) {
        const int cur_batch_size = std::min(n_total - i, BATCH_SIZE);
        LOGv("%s: Preparing a batch size of %d starting at: %d", __func__, cur_batch_size, i);

        // Shift context (as many times as needed) if the batch cannot fit
        while (current_position + cur_batch_size >= g_n_ctx - OVERFLOW_HEADROOM) {
            LOGw("%s: Current batch won't fit into context! Shifting...", __func__);
            if (!shift_context()) {
                LOGe("%s: Not enough room in context", __func__);
                return 3;
            }
        }

        // Add tokens to the batch with proper positions
        batch.clear();
        for (int j = 0; j < cur_batch_size; j++) {
            const bool want_logit = compute_last_logit && (i + j == n_total - 1);
            batch.add(tokens[i + j], current_position + j, 0, want_logit);
        }

        // Decode this batch
        const int decode_result = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (decode_result) {
            LOGe("%s: llama_decode failed w/ %d", __func__, decode_result);
            return 1;
        }
        current_position += cur_batch_size;
    }
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_processSystemPrompt(
        JNIEnv *env,
        jobject /*unused*/,
        jstring jsystem_prompt
) {
    if (!g_context || !g_model) {
        LOGe("%s: model is not ready", __func__);
        return 1;
    }

    // Reset long-term & short-term states
    reset_long_term_states();
    reset_short_term_states();

    // Obtain system prompt
    const std::string system_prompt = jstring_to_utf8(env, jsystem_prompt);
    LOGd("%s: System prompt received (%d bytes)", __func__, (int) system_prompt.size());
    std::string formatted_system_prompt(system_prompt);

    // Format system prompt if applicable
    const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_chat_template) {
        formatted_system_prompt = chat_add_and_format(ROLE_SYSTEM, system_prompt);
    }

    // Tokenize system prompt (start of the conversation: add BOS when the model wants one)
    const auto system_tokens = common_tokenize(g_context, formatted_system_prompt,
                                               true, has_chat_template);

    // Handle context overflow
    const int max_batch_size = g_n_ctx - OVERFLOW_HEADROOM;
    if ((int) system_tokens.size() > max_batch_size) {
        LOGe("%s: System prompt too long for context! %d tokens, max: %d",
             __func__, (int) system_tokens.size(), max_batch_size);
        reset_long_term_states();
        return 1;
    }

    // Decode system tokens in batches
    if (decode_tokens_in_batches(g_context, g_batch, system_tokens)) {
        LOGe("%s: llama_decode() failed!", __func__);
        return 2;
    }

    // Update position
    system_prompt_position = current_position;
    return 0;
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_processUserPrompt(
        JNIEnv *env,
        jobject /*unused*/,
        jstring juser_prompt,
        jint n_predict
) {
    // Reset short-term states
    reset_short_term_states();

    if (!g_context || !g_model || !g_sampler) {
        LOGe("%s: model is not ready", __func__);
        return 4;
    }

    // Each answer starts with a clean repetition history (don't penalize words from earlier turns)
    common_sampler_reset(g_sampler);

    // Obtain user prompt
    const std::string user_prompt = jstring_to_utf8(env, juser_prompt);
    LOGd("%s: User prompt received (%d bytes)", __func__, (int) user_prompt.size());
    std::string formatted_user_prompt(user_prompt);

    // Format user prompt if applicable
    const bool has_chat_template = common_chat_templates_was_explicit(g_chat_templates.get());
    if (has_chat_template) {
        formatted_user_prompt = chat_add_and_format(ROLE_USER, user_prompt);
    }
    auto undo_user_message = [&]() {
        if (has_chat_template && !chat_msgs.empty()) { chat_msgs.pop_back(); }
    };

    // Tokenize. Special tokens (BOS) only belong at the very start of the conversation.
    const bool is_first_in_context = (current_position == 0);
    auto user_tokens = common_tokenize(g_context, formatted_user_prompt,
                                       is_first_in_context, has_chat_template);
    if (user_tokens.empty()) {
        LOGe("%s: empty prompt", __func__);
        undo_user_message();
        return 4;
    }

    // Make sure the prompt fits, always leaving room for the answer.
    // If it is too long, keep its beginning (role header) and its end (question + assistant header).
    const int reply_room = std::max(64, g_n_ctx / 8);
    const int max_prompt_tokens = g_n_ctx - OVERFLOW_HEADROOM - (int) system_prompt_position - reply_room;
    if (max_prompt_tokens < PROMPT_HEAD_KEEP + 8) {
        LOGe("%s: no room in context for a prompt", __func__);
        undo_user_message();
        return 3;
    }
    if ((int) user_tokens.size() > max_prompt_tokens) {
        const int skipped_tokens = (int) user_tokens.size() - max_prompt_tokens;
        llama_tokens trimmed(user_tokens.begin(), user_tokens.begin() + PROMPT_HEAD_KEEP);
        trimmed.insert(trimmed.end(),
                       user_tokens.end() - (max_prompt_tokens - PROMPT_HEAD_KEEP),
                       user_tokens.end());
        user_tokens = std::move(trimmed);
        LOGw("%s: User prompt too long! Skipped %d tokens!", __func__, skipped_tokens);
    }

    // Decode user tokens in batches (advances current_position)
    const int decode_result = decode_tokens_in_batches(g_context, g_batch, user_tokens, true);
    if (decode_result) {
        LOGe("%s: llama_decode() failed!", __func__);
        undo_user_message();
        return decode_result == 3 ? 3 : 2;
    }

    // Generation may use at most n_predict new tokens
    stop_generation_position = current_position + std::max(1, (int) n_predict);
    generation_active = true;
    return 0;
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_generateNextToken(
        JNIEnv *env,
        jobject /*unused*/
) {
    if (!g_context || !g_model || !g_sampler || !generation_active) {
        return nullptr;
    }

    // Infinite text generation via context shifting
    if (current_position >= g_n_ctx - OVERFLOW_HEADROOM) {
        LOGw("%s: Context full! Shifting...", __func__);
        if (!shift_context()) {
            LOGw("%s: STOP: context full and cannot be shifted", __func__);
            finish_turn(assistant_ss.str(), false);
            return nullptr;
        }
    }

    // Stop if reaching the marked position
    if (current_position >= stop_generation_position) {
        LOGw("%s: STOP: hitting stop position: %d", __func__, stop_generation_position);
        finish_turn(assistant_ss.str(), false);
        return nullptr;
    }

    // Sample next token
    const auto new_token_id = common_sampler_sample(g_sampler, g_context, -1);
    common_sampler_accept(g_sampler, new_token_id, true);

    // Populate the batch with new token, then decode
    g_batch.clear();
    g_batch.add(new_token_id, current_position, 0, true);
    if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
        LOGe("%s: llama_decode() failed for generated token", __func__);
        finish_turn(assistant_ss.str(), true);
        return nullptr;
    }

    // Update position
    current_position++;

    // Stop if next token is EOG
    if (llama_vocab_is_eog(llama_model_get_vocab(g_model), new_token_id)) {
        LOGd("id: %d,\tIS EOG!\nSTOP.", new_token_id);
        finish_turn(assistant_ss.str(), true);
        return nullptr;
    }

    // If not EOG, convert to text
    auto new_token_chars = common_token_to_piece(g_context, new_token_id);
    generated_tokens.push_back(new_token_id);
    generated_pieces.push_back(new_token_chars);

    // Loop guard: if the model is stuck repeating the same block, cut it and end the answer
    const int loop_excess = find_loop_excess(generated_tokens);
    if (loop_excess > 0) {
        LOGw("%s: Repetition loop detected, stopping (dropping %d tokens)", __func__, loop_excess);
        llama_memory_seq_rm(llama_get_memory(g_context), 0, current_position - loop_excess, -1);
        current_position -= loop_excess;
        generated_tokens.resize(generated_tokens.size() - loop_excess);
        generated_pieces.resize(generated_pieces.size() - loop_excess);
        std::string raw;
        for (const auto &piece : generated_pieces) { raw += piece; }
        raw.resize(utf8_complete_prefix_len(raw));
        finish_turn(sanitize_utf8(raw), false);
        return nullptr;
    }

    // Only hand over complete UTF-8 characters; keep the unfinished bytes for the next token
    cached_token_chars += new_token_chars;
    const size_t n_ready = utf8_complete_prefix_len(cached_token_chars);
    if (n_ready == 0) {
        LOGv("id: %d,\tappend to cache", new_token_id);
        return env->NewStringUTF("");
    }
    const std::string ready = sanitize_utf8(cached_token_chars.substr(0, n_ready));
    cached_token_chars.erase(0, n_ready);
    assistant_ss << ready;
    return utf8_to_jstring(env, ready);
}


extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_unload(JNIEnv * /*unused*/, jobject /*unused*/) {
    // Free up resources (safe to call more than once)
    release_resources();
}

extern "C"
JNIEXPORT void JNICALL
Java_com_arm_aichat_internal_InferenceEngineImpl_shutdown(JNIEnv *, jobject /*unused*/) {
    llama_backend_free();
}
