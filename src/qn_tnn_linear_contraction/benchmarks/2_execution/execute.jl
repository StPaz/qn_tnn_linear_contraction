# Execute every planner's contraction path with QN ITensors, and run ITensor's own
# optimal_contraction_sequence.
#
#     julia execute.jl exec_input.json exec_output.json [itensor_max_n = 12]
#
# Needs Julia >= 1.10 with ITensors, TensorOperations (the backend of
# optimal_contraction_sequence, loaded as a package extension of ITensors) and JSON:
#     julia -e 'using Pkg; Pkg.add(["ITensors", "TensorOperations", "JSON"])'
# The first run precompiles ITensors, which takes a few minutes.
#
# For each network in the input (written by run_execution.py or by
# examples/6_benchmark):
#   * every leg e becomes an Index with one QN("N", q) => d(e)(q) sector per charge;
#     a tensor holds the Index where its sign is +1 (Out) and dag(Index) where it
#     is -1 (In); random_itensor(QN("N", f(T)), legs...) keeps exactly the blocks
#     T_c with c in Adm(T);
#   * every planner's SSA path is contracted; before each contraction the
#     block-pair multiply-accumulates are counted from the two operands' stored
#     blocks, and the total must equal the qn-cost the input states;
#   * the path is timed: one warm-up, then batches doubled until one takes
#     >= 50 ms, median and minimum over >= 5 batches, in ms (a call above two
#     seconds is timed once);
#   * for n <= itensor_max_n, ITensor's optimal_contraction_sequence is recorded
#     as the planner `itensor_optimal`: its sequence (0-based nested arrays), its
#     optimisation time, and the execution time and count of its sequence.  The
#     sequence is priced in Python afterwards.
#
# Output: {key: {planner: {median_ms, min_ms, calls_per_batch, batches, count},
#                "itensor_optimal": {tree, optimise: {...}, median_ms, ..., count}}}

using ITensors
using TensorOperations      # backend for ITensors.optimal_contraction_sequence
using JSON
using Random
using Statistics

const MIN_BATCH_NS = 50_000_000
const BATCHES = 5
const SLOW_CALL_NS = 2_000_000_000

# intermediates of order >= 14 are expected here; the warning prints a stacktrace per contraction
ITensors.disable_warn_order()

# random_itensor (ITensors >= 0.7); randomITensor before
const rand_itensor = isdefined(ITensors, :random_itensor) ? ITensors.random_itensor :
                     ITensors.randomITensor

"""Block-pair multiply-accumulates of A * B: for every pair of stored blocks agreeing
on the shared legs, the product of the dimensions of every leg of the pair."""
function count_macs(A::ITensor, B::ITensor)
    ia, ib = collect(inds(A)), collect(inds(B))
    shared = commoninds(A, B)
    isempty(shared) && error("the two clusters share no bond")
    ca = [findfirst(==(c), ia) for c in shared]
    cb = [findfirst(==(c), ib) for c in shared]
    rest_b = Dict{Vector{Int},Int}()             # charges on the cut -> sum of B's uncontracted sizes
    for b in nzblocks(B)
        key = [Int(b[k]) for k in cb]
        sz = prod((blockdim(ib[k], Int(b[k])) for k in eachindex(ib) if !(k in cb)); init=1)
        rest_b[key] = get(rest_b, key, 0) + sz
    end
    total = 0
    for a in nzblocks(A)
        key = [Int(a[k]) for k in ca]
        total += prod((blockdim(ia[k], Int(a[k])) for k in eachindex(ia)); init=1) * get(rest_b, key, 0)
    end
    return total
end

function build(net)
    idx = Dict{String,Index}()
    for (leg, prof) in net["legs"]
        qs = sort([parse(Int, q) for q in keys(prof)])
        idx[leg] = Index([QN("N", q) => Int(prof[string(q)]) for q in qs]; tags=leg)
    end
    Random.seed!(0)
    ts = ITensor[]
    for row in net["tensors"]
        name, legs, signs, flux = row[1], row[2], row[3], Int(row[4])
        is = [Int(s) == 1 ? idx[l] : dag(idx[l]) for (l, s) in zip(legs, signs)]
        push!(ts, rand_itensor(QN("N", flux), is...))
    end
    return ts
end

"""Contract along an SSA path (0-based ids; result k gets id n + k)."""
function run_path(ts, path; count=false)
    ops = Vector{ITensor}(copy(ts))
    macs = 0
    for step in path
        a, b = Int(step[1]), Int(step[2])
        A, B = ops[a+1], ops[b+1]
        count && (macs += count_macs(A, B))
        push!(ops, A * B)
    end
    return ops[end], macs
end

function time_call(f; warmup=true)
    warmup && f()                                         # warm-up (includes compilation)
    k = 1
    dt = 0
    while true
        t0 = time_ns()
        for _ in 1:k
            f()
        end
        dt = time_ns() - t0
        dt >= MIN_BATCH_NS && break
        k *= 2
    end
    per_call = [dt / k]
    batches = dt > SLOW_CALL_NS ? 1 : BATCHES
    while length(per_call) < batches
        t0 = time_ns()
        for _ in 1:k
            f()
        end
        push!(per_call, (time_ns() - t0) / k)
    end
    return Dict("calls_per_batch" => k, "batches" => length(per_call),
                "median_ms" => median(per_call) / 1e6, "min_ms" => minimum(per_call) / 1e6)
end

"""ITensor's nested sequence (1-based) -> nested 0-based arrays, and an SSA path."""
seq_to_tree(s::Integer) = Int(s) - 1
seq_to_tree(s) = length(s) == 2 ? Any[seq_to_tree(s[1]), seq_to_tree(s[2])] :
                 error("expected a binary sequence, got $s")

function tree_to_ssa(tree, n)
    path = Vector{Vector{Int}}()
    next = Ref(n)
    function walk(t)
        t isa Integer && return Int(t)
        a, b = walk(t[1]), walk(t[2])
        push!(path, [a, b])
        id = next[]
        next[] += 1
        return id
    end
    walk(tree)
    return path
end

function main(inpath, outpath, itensor_max_n)
    # without the extension, ITensors.optimal_contraction_sequence is a fallback that throws
    Base.get_extension(ITensors, :ITensorsTensorOperationsExt) === nothing &&
        error("ITensors' TensorOperations extension is not loaded: install TensorOperations " *
              "in this environment (Pkg.add(\"TensorOperations\"))")
    jobs = JSON.parsefile(inpath; dicttype=Dict{String,Any})
    out = Dict{String,Any}()
    for (j, job) in enumerate(jobs)
        key = job["key"]
        ts = build(job["net"])
        n = length(ts)
        res = Dict{String,Any}()
        for (planner, path) in job["paths"]
            expected = Int(job["qn_cost"][planner])
            print("  ", key, "  ", planner, "  qn-cost ", expected, " ... ")
            flush(stdout)
            t0 = time_ns()
            _, macs = run_path(ts, path; count=true)      # also serves as the warm-up
            println(round((time_ns() - t0) / 1e9; digits=2), " s")
            flush(stdout)
            macs == expected || error("$key $planner: counted $macs block-pair MACs, qn-cost $expected")
            r = time_call(() -> run_path(ts, path); warmup=false)
            r["count"] = macs
            res[planner] = r
        end
        if n <= itensor_max_n
            seq = ITensors.optimal_contraction_sequence(ts)
            topt = time_call(() -> ITensors.optimal_contraction_sequence(ts))
            tree = seq_to_tree(seq)
            path = tree_to_ssa(tree, n)
            r = Dict{String,Any}("tree" => tree, "optimise" => topt)
            try
                _, macs = run_path(ts, path; count=true)
                merge!(r, time_call(() -> run_path(ts, path)))
                r["count"] = macs
            catch e
                r["error"] = sprint(showerror, e)
            end
            res["itensor_optimal"] = r
        end
        out[key] = res
        println("[", j, "/", length(jobs), "] ", key, "  n=", n, "  ", length(job["paths"]), " paths, counts match",
                n <= itensor_max_n ? ", itensor_optimal done" : "")
        flush(stdout)
    end
    open(outpath, "w") do f
        JSON.print(f, out, 1)
    end
    println("wrote ", outpath)
end

length(ARGS) >= 2 || error("usage: julia execute.jl exec_input.json exec_output.json [itensor_max_n]")
main(ARGS[1], ARGS[2], length(ARGS) >= 3 ? parse(Int, ARGS[3]) : 12)
