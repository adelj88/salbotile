// Persistent TensileLite benchmark server built directly on libtensilelite-client-common.a.
//
// Reuses TensileLite's own option parser, ClientProblemFactory, DataInitialization, rotating
// buffer manager, ReferenceValidator, and solution predicates so every TensileLite extension
// (bias, activations, UseE, ScaleAB/CD/AlphaVec, MXFP4/FP6/FP8, 2:4 sparsity, grouped GEMM,
// swizzled tensors, MaxWorkspaceSize) works identically to tensilelite-client while keeping
// GPU tensors and per-shape CPU validation references cached across all optimization rounds.

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/MasterSolutionLibrary.hpp>
#include <Tensile/Tensile.hpp>
#include <Tensile/hip/HipHardware.hpp>
#include <Tensile/hip/HipSolutionAdapter.hpp>

#include "ClientProblemFactory.hpp"
#include "DataInitialization.hpp"
#include "ResultReporter.hpp"
#include "MetaResultReporter.hpp"
#include "ProgramOptions.hpp"
#include "ReferenceValidator.hpp"

#include <hip/hip_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

// Provided by TensileLite's client/main.cpp (compiled with -Dmain=tensile_client_orig_main).
namespace TensileLite
{
    namespace Client
    {
        po::variables_map         parse_args(int argc, const char* argv[]);
        std::shared_ptr<Hardware> GetHardware(po::variables_map const& args);
        hipStream_t               GetStream(po::variables_map const& args);
    }
}

namespace
{

constexpr const char* kReadyBanner = "SALBO_RUNNER_READY";

struct PersistentClientServer
{
    using Problem  = TensileLite::ContractionProblemGemm;
    using Solution = TensileLite::ContractionSolution;
    using Master   = TensileLite::MasterSolutionLibrary<Problem, Solution>;

    TensileLite::Client::po::variables_map                     args;
    std::shared_ptr<TensileLite::Hardware>                     hardware;
    hipStream_t                                                stream         = nullptr;
    hipEvent_t                                                 ev_start       = nullptr;
    hipEvent_t                                                 ev_stop        = nullptr;
    std::unique_ptr<TensileLite::Client::ClientProblemFactory> problem_factory;
    std::shared_ptr<TensileLite::Client::DataInitialization>   data_init;
    std::shared_ptr<TensileLite::Client::MetaResultReporter>   quiet_reporter;
    std::unique_ptr<TensileLite::Client::ReferenceValidator>   validator;
    bool                                                       validate_enabled      = false;
    size_t                                                     min_flops_per_sync    = 0;
    int                                                        max_enqueues_per_sync = -1;
    bool                                                       has_last_eval         = false;
    std::chrono::steady_clock::time_point                      last_eval_end{};

    std::unique_ptr<TensileLite::hip::SolutionAdapter> adapter;
    std::shared_ptr<Master>                            library;

    // Cache the prepared rotating GPU inputs (and active ReferenceValidator state) per problem.
    int                                                      cached_prob_idx    = -1;
    int                                                      validated_prob_idx = -1;
    std::vector<std::shared_ptr<TensileLite::ProblemInputs>> cached_inputs;

    bool init(int argc, const char* argv[])
    {
        try
        {
            args = TensileLite::Client::parse_args(argc, argv);
            if(args.count("device-idx"))
            {
                int dev_idx = args["device-idx"].as<int>();
                if(hipSetDevice(dev_idx) != hipSuccess)
                {
                    std::cerr << "PersistentClientServer hipSetDevice(" << dev_idx << ") failed"
                              << std::endl;
                    return false;
                }
            }
            hardware        = TensileLite::Client::GetHardware(args);
            stream          = TensileLite::Client::GetStream(args);
            problem_factory = std::make_unique<TensileLite::Client::ClientProblemFactory>(args);
            data_init       = std::make_shared<TensileLite::Client::DataInitialization>(
                args, *problem_factory);
            quiet_reporter  = std::make_shared<TensileLite::Client::MetaResultReporter>();
            validate_enabled
                = args.count("num-elements-to-validate")
                  && args["num-elements-to-validate"].as<int>() != 0;
            if(args.count("min-flops-per-sync"))
            {
                min_flops_per_sync = args["min-flops-per-sync"].as<size_t>();
            }
            if(args.count("max-enqueues-per-sync"))
            {
                max_enqueues_per_sync = args["max-enqueues-per-sync"].as<int>();
            }
            if(validate_enabled)
            {
                validator = std::make_unique<TensileLite::Client::ReferenceValidator>(args, data_init);
                validator->setReporter(quiet_reporter);
            }

            if(hipEventCreate(&ev_start) != hipSuccess || hipEventCreate(&ev_stop) != hipSuccess)
            {
                return false;
            }
            return hardware != nullptr && !problem_factory->problems().empty();
        }
        catch(std::exception const& ex)
        {
            std::cerr << "PersistentClientServer init failed: " << ex.what() << std::endl;
            return false;
        }
    }

    ~PersistentClientServer()
    {
        validator.reset();
        cached_inputs.clear();
        adapter.reset();
        library.reset();
        data_init.reset();
        problem_factory.reset();
        if(ev_start != nullptr)
        {
            (void)hipEventDestroy(ev_start);
        }
        if(ev_stop != nullptr)
        {
            (void)hipEventDestroy(ev_stop);
        }
    }

    std::string handle_load(std::string const& lib_path, std::vector<std::string> const& co_paths)
    {
        try
        {
            auto base_lib = TensileLite::LoadLibraryFile<Problem, Solution>(lib_path);
            auto master   = std::dynamic_pointer_cast<Master>(base_lib);
            if(!master)
            {
                return "ERR failed_to_load_master_library";
            }

            auto next_adapter = std::make_unique<TensileLite::hip::SolutionAdapter>(false);
            for(auto const& co : co_paths)
            {
                hipError_t err = next_adapter->loadCodeObjectFile(co);
                if(err != hipSuccess)
                {
                    return "ERR loadCodeObjectFile_failed " + co;
                }
            }

            library = std::move(master);
            adapter = std::move(next_adapter);
            return "OK " + std::to_string(library->solutions.size());
        }
        catch(std::exception const& ex)
        {
            return std::string("ERR ") + ex.what();
        }
    }

    static double problem_flops(TensileLite::ContractionProblem const* problem)
    {
        if(auto const* gemm = dynamic_cast<TensileLite::ContractionProblemGemm const*>(problem))
        {
            return static_cast<double>(gemm->flopCount());
        }
        if(auto const* grouped
           = dynamic_cast<TensileLite::ContractionProblemGroupedGemm const*>(problem))
        {
            double total = 0.0;
            for(auto const& g : grouped->gemms)
            {
                total += static_cast<double>(g.flopCount());
            }
            return total;
        }
        return 0.0;
    }

    bool check_predicates(Solution const&                        solution,
                          TensileLite::ContractionProblem const* problem,
                          std::string&                           err_reason) const
    {
        if(solution.hardwarePredicate && !(*solution.hardwarePredicate)(*hardware))
        {
            err_reason = "hardware_predicate";
            return false;
        }
        size_t max_ws = problem_factory->workspaceSize();
        if(auto const* gemm = dynamic_cast<TensileLite::ContractionProblemGemm const*>(problem))
        {
            if(solution.problemPredicate && !(*solution.problemPredicate)(*gemm))
            {
                err_reason = "problem_predicate";
                return false;
            }
            TensileLite::Task task(*hardware, *gemm, solution);
            if(solution.taskPredicate && !(*solution.taskPredicate)(task))
            {
                err_reason = "task_predicate";
                return false;
            }
            if(solution.requiredWorkspaceSize(*gemm, *hardware) > max_ws)
            {
                err_reason = "workspace_exceeded";
                return false;
            }
            return true;
        }
        if(auto const* grouped
           = dynamic_cast<TensileLite::ContractionProblemGroupedGemm const*>(problem))
        {
            for(auto const& g : grouped->gemms)
            {
                if(solution.problemPredicate && !(*solution.problemPredicate)(g))
                {
                    err_reason = "problem_predicate";
                    return false;
                }
                TensileLite::Task task(*hardware, g, solution);
                if(solution.taskPredicate && !(*solution.taskPredicate)(task))
                {
                    err_reason = "task_predicate";
                    return false;
                }
            }
            if(solution.requiredWorkspaceSizeGroupedGemm(grouped->gemms, *hardware) > max_ws)
            {
                err_reason = "workspace_exceeded";
                return false;
            }
            return true;
        }
        err_reason = "unsupported_problem_class";
        return false;
    }

    std::string handle_bench(int sol_idx, int prob_idx, int warmup, int iters, bool do_validate)
    {
        if(!library || !adapter)
        {
            return "ERR no_library_loaded";
        }
        auto const& problems = problem_factory->problems();
        if(prob_idx < 0 || static_cast<size_t>(prob_idx) >= problems.size())
        {
            return "ERR invalid_problem_index";
        }
        auto it = library->solutions.find(sol_idx);
        if(it == library->solutions.end() || !it->second)
        {
            return "ERR invalid_solution_index";
        }

        auto const& solution = it->second;
        auto*       problem  = problems[static_cast<size_t>(prob_idx)].get();

        std::string pred_err;
        if(!check_predicates(*solution, problem, pred_err))
        {
            return "ERR " + pred_err;
        }

        try
        {
            double flops  = problem_flops(problem);
            int    n_warm = std::max(1, warmup);
            int    n_iters = std::max(1, iters);
            if(min_flops_per_sync > 0 && flops > 0.0)
            {
                size_t by_flops
                    = static_cast<size_t>(std::ceil(static_cast<double>(min_flops_per_sync) / flops));
                size_t cap = (max_enqueues_per_sync > 0)
                                 ? static_cast<size_t>(max_enqueues_per_sync)
                                 : size_t{256};
                n_iters    = static_cast<int>(
                    std::min<size_t>(std::max<size_t>(static_cast<size_t>(n_iters), by_flops), cap));
            }

            if(cached_prob_idx != prob_idx || cached_inputs.empty())
            {
                data_init->preProblem(problem);
                if(validator && do_validate)
                {
                    validator->preProblem(problem);
                    validated_prob_idx = prob_idx;
                }
                auto   base_inputs = data_init->prepareGPUInputs(problem);
                size_t max_rot     = static_cast<size_t>(std::max(n_warm, n_iters));
                cached_inputs
                    = data_init->prepareRotatingGPUOutput(max_rot, problem, base_inputs, stream);
                if(hipDeviceSynchronize() != hipSuccess)
                {
                    cached_prob_idx = -1;
                    cached_inputs.clear();
                    return "ERR rotating_sync_failed";
                }
                cached_prob_idx = prob_idx;
            }
            else if(validator && do_validate && validated_prob_idx != prob_idx)
            {
                validator->preProblem(problem);
                validated_prob_idx = prob_idx;
            }

            if(cached_inputs.empty())
            {
                return "ERR empty_inputs";
            }

            // Validate against freshly reset GPU output D before timing (matching
            // tensilelite-client's lifecycle) so stale output from an earlier valid kernel on the
            // same shape can never mask a broken kernel that skips writes or early-exits.
            bool run_val     = validator && do_validate;
            int  errs_before = run_val ? validator->error() : 0;
            if(run_val)
            {
                data_init->preSolution(solution.get());
                validator->preSolution(solution.get());
                auto fresh_inputs = data_init->prepareGPUInputs(problem);
                if(hipDeviceSynchronize() != hipSuccess)
                {
                    return "ERR val_prepare_sync_failed";
                }
                auto val_kernels = solution->solve(*problem, *fresh_inputs, *hardware, nullptr, 0, stream);
                if(val_kernels.empty())
                {
                    return "ERR solve_empty";
                }
                hipError_t verr = adapter->launchKernels(val_kernels, stream, nullptr, nullptr);
                if(verr != hipSuccess)
                {
                    return "ERR val_launch_failed";
                }
                if(hipStreamSynchronize(stream) != hipSuccess)
                {
                    return "ERR val_sync_failed";
                }
                TensileLite::Client::TimingEvents empty_events(0, 0);
                validator->postWarmup(empty_events, empty_events, stream);
                validator->validateWarmups(fresh_inputs, empty_events, empty_events);
                validator->postSolution();
                if(validator->error() > errs_before)
                {
                    return "ERR validation_failed";
                }
            }

            std::vector<std::vector<TensileLite::KernelInvocation>> slot_kernels;
            slot_kernels.reserve(cached_inputs.size());
            for(auto const& inp : cached_inputs)
            {
                auto kernels = solution->solve(*problem, *inp, *hardware, nullptr, 0, stream);
                if(kernels.empty())
                {
                    return "ERR solve_empty";
                }
                slot_kernels.push_back(std::move(kernels));
            }

            size_t num_slots = slot_kernels.size();

            // After CPU compile pauses (>100 ms idle), wake GPU boost clocks (~20 ms) before
            // timing so the first kernels of a round are not measured at idle P-state frequencies.
            auto now = std::chrono::steady_clock::now();
            bool need_clock_wake
                = !has_last_eval
                  || std::chrono::duration_cast<std::chrono::milliseconds>(now - last_eval_end).count()
                         >= 100;
            if(need_clock_wake)
            {
                auto wake_start = std::chrono::steady_clock::now();
                for(int chunk = 0; chunk < 250; ++chunk)
                {
                    for(int k = 0; k < 8; ++k)
                    {
                        hipError_t err = adapter->launchKernels(
                            slot_kernels[static_cast<size_t>(k) % num_slots], stream, nullptr, nullptr);
                        if(err != hipSuccess)
                        {
                            return "ERR warmup_launch_failed";
                        }
                    }
                    if(hipStreamSynchronize(stream) != hipSuccess)
                    {
                        return "ERR warmup_sync_failed";
                    }
                    auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now() - wake_start)
                                       .count();
                    if(wake_ms >= 20)
                    {
                        break;
                    }
                }
            }

            for(int w = 0; w < n_warm; ++w)
            {
                hipError_t err = adapter->launchKernels(
                    slot_kernels[static_cast<size_t>(w) % num_slots], stream, nullptr, nullptr);
                if(err != hipSuccess)
                {
                    return "ERR warmup_launch_failed";
                }
            }
            if(hipStreamSynchronize(stream) != hipSuccess)
            {
                return "ERR warmup_sync_failed";
            }

            if(hipEventRecord(ev_start, stream) != hipSuccess)
            {
                return "ERR event_record_start_failed";
            }
            for(int i = 0; i < n_iters; ++i)
            {
                hipError_t err = adapter->launchKernels(
                    slot_kernels[static_cast<size_t>(i) % num_slots], stream, nullptr, nullptr);
                if(err != hipSuccess)
                {
                    return "ERR bench_launch_failed";
                }
            }
            if(hipEventRecord(ev_stop, stream) != hipSuccess
               || hipEventSynchronize(ev_stop) != hipSuccess)
            {
                return "ERR bench_sync_failed";
            }
            last_eval_end = std::chrono::steady_clock::now();
            has_last_eval = true;

            float elapsed_ms = 0.0f;
            if(hipEventElapsedTime(&elapsed_ms, ev_start, ev_stop) != hipSuccess
               || elapsed_ms <= 0.0f)
            {
                return "ERR invalid_elapsed_time";
            }

            double avg_us = (static_cast<double>(elapsed_ms) * 1000.0) / static_cast<double>(n_iters);
            double gflops = flops / (avg_us * 1000.0);

            char buf[128];
            std::snprintf(buf, sizeof(buf), "OK %.6f %.6f", gflops, avg_us);
            return std::string(buf);
        }
        catch(std::exception const& ex)
        {
            return std::string("ERR ") + ex.what();
        }
    }
};

} // namespace

int main(int argc, const char* argv[])
{
    // Isolate the line-based protocol onto a dedicated descriptor and redirect stdout -> stderr
    // so TensileLite library chatter (config loading, validator reports) never corrupts framing.
    int proto_fd = dup(STDOUT_FILENO);
    if(proto_fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
    {
        return 1;
    }
    FILE* proto_out = fdopen(proto_fd, "w");
    if(proto_out == nullptr)
    {
        return 1;
    }

    auto send_line = [proto_out](std::string const& msg) {
        std::fprintf(proto_out, "%s\n", msg.c_str());
        std::fflush(proto_out);
    };

    PersistentClientServer server;
    if(!server.init(argc, argv))
    {
        std::fclose(proto_out);
        return 1;
    }

    send_line(std::string(kReadyBanner) + " "
              + std::to_string(server.problem_factory->problems().size()));

    std::string line;
    while(std::getline(std::cin, line))
    {
        if(line.empty())
        {
            continue;
        }
        std::istringstream iss(line);
        std::string        cmd;
        iss >> cmd;

        if(cmd == "QUIT")
        {
            break;
        }
        else if(cmd == "LOAD")
        {
            std::string lib_path;
            size_t      num_co = 0;
            iss >> lib_path >> num_co;
            std::vector<std::string> co_paths;
            co_paths.reserve(num_co);
            for(size_t idx = 0; idx < num_co; ++idx)
            {
                std::string co;
                iss >> co;
                co_paths.push_back(co);
            }
            send_line(server.handle_load(lib_path, co_paths));
        }
        else if(cmd == "BENCH")
        {
            int sol_idx = 0, prob_idx = 0, warmup = 5, iters = 10, do_val = 1;
            iss >> sol_idx >> prob_idx >> warmup >> iters;
            if(!(iss >> do_val))
            {
                do_val = 1;
            }
            send_line(server.handle_bench(sol_idx, prob_idx, warmup, iters, do_val != 0));
        }
        else
        {
            send_line("ERR unknown_command");
        }
    }

    std::fclose(proto_out);
    return 0;
}
