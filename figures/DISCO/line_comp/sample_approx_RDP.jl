using CSV
using DataFrames
using Statistics
using Printf

# Plotting setup
import PyPlot; plt = PyPlot; mpl = plt.matplotlib; plt.ioff()

"""
    simplify_cb_trend(mus, cbs, max_error_ms)

Finds a minimal subset of μ positions such that linear interpolation between them
reproduces `cbs` with a maximum absolute error <= `max_error_ms` (in m/s).
"""
function simplify_cb_trend(mus::AbstractVector{T}, cbs::AbstractVector{T}, max_error_ms::T) where {T<:Real}
    n = length(mus)
    @assert n >= 2 "Input must have at least 2 points"
    @assert length(cbs) == n "mus and cbs must have equal length"

    keep = falses(n)
    keep[1] = true
    keep[n] = true

    function rdp!(first_idx::Int, last_idx::Int)
        if last_idx <= first_idx + 1
            return
        end

        mu_start, cb_start = mus[first_idx], cbs[first_idx]
        mu_end,   cb_end   = mus[last_idx],  cbs[last_idx]

        max_dist = 0.0
        max_idx = first_idx

        dmu = mu_end - mu_start
        if abs(dmu) > 1e-12
            slope = (cb_end - cb_start) / dmu
            for i in (first_idx + 1):(last_idx - 1)
                cb_interp = cb_start + slope * (mus[i] - mu_start)
                err = abs(cbs[i] - cb_interp)
                if !isnan(err) && err > max_dist
                    max_dist = err
                    max_idx = i
                end
            end
        end

        if max_dist > max_error_ms
            keep[max_idx] = true
            rdp!(first_idx, max_idx)
            rdp!(max_idx, last_idx)
        end
    end

    rdp!(1, n)

    idx_keep = findall(keep)
    return mus[idx_keep], cbs[idx_keep], idx_keep
end

"""
    reconstruct_cb(selected_mus, selected_cbs, query_mus)

Evaluates 1D linear interpolation of the simplified (μ, CB) nodes at query_mus.
"""
function reconstruct_cb(selected_mus::AbstractVector{T}, selected_cbs::AbstractVector{T}, query_mus::AbstractVector{T}) where {T<:Real}
    p = sortperm(selected_mus)
    x = selected_mus[p]
    y = selected_cbs[p]
    n = length(x)

    return map(query_mus) do q
        if isnan(q)
            return NaN
        elseif q <= x[1]
            return y[1] + (q - x[1]) * (y[2] - y[1]) / (x[2] - x[1])
        elseif q >= x[end]
            return y[end] + (q - x[end]) * (y[end] - y[end-1]) / (x[end] - x[end-1])
        else
            idx = searchsortedlast(x, q)
            idx = clamp(idx, 1, n - 1)
            t = (q - x[idx]) / (x[idx+1] - x[idx])
            return y[idx] + t * (y[idx+1] - y[idx])
        end
    end
end

# ---------------- MAIN EXECUTION ----------------

lines_to_do = ["FeI_5250.2", "FeI_6151", "FeI_6173"]
lines_to_do_disco = ["Fe5250", "Fe6152", "Fe6173"]
tol_ms = 20.0  # Target error tolerance in m/s

fig, axs = plt.subplots(
    2, 3, 
    figsize=(16, 7.5), 
    sharex=true, 
    sharey="row",
    gridspec_kw=Dict("hspace" => 0.08, "wspace" => 0.08)
)

println("=================================================================")
println(" DISCO CB(μ) Linear Interpolation Simplification & Validation")
println(" Target Tolerance: ±$(tol_ms) m/s")
println("=================================================================")

for (col_idx, target_line) in enumerate(lines_to_do)
    ax_top = axs[1, col_idx]
    ax_bot = axs[2, col_idx]

    disco_tag = lines_to_do_disco[col_idx]
    csv_filename = "data/disco_$(disco_tag)_cb.csv"
    
    if !isfile(csv_filename)
        possible_csvs = filter(f -> endswith(f, "_cb.csv") && contains(f, disco_tag), readdir(".", join=true))
        if isempty(possible_csvs) && isdir("data")
            possible_csvs = filter(f -> endswith(f, "_cb.csv") && contains(f, disco_tag), readdir("data", join=true))
        end
        if !isempty(possible_csvs)
            csv_filename = possible_csvs[1]
        end
    end

    if !isfile(csv_filename)
        @warn "CSV file for $target_line ($csv_filename) not found, skipping..."
        continue
    end

    println("\nColumn $col_idx: Processing $target_line ($csv_filename)...")
    df = CSV.read(csv_filename, DataFrame)
    
    # Drop missing values and filter NaNs
    clean_df = dropmissing(df[:, [:Mu, :DISCOCB]])
    raw_cb = Vector{Float64}(clean_df.DISCOCB)
    raw_mu = Vector{Float64}(clean_df.Mu)
    valid_mask = .!isnan.(raw_cb) .& .!isnan.(raw_mu)

    DISCOCB = raw_cb[valid_mask]
    mus_fine = raw_mu[valid_mask]

    # Sort monotonically by μ
    p_sort = sortperm(mus_fine)
    mus_fine = mus_fine[p_sort]
    DISCOCB = DISCOCB[p_sort]

    # 1. Run RDP simplification
    sel_mus, sel_cbs, sel_idx = simplify_cb_trend(mus_fine, DISCOCB, tol_ms)

    # 2. Evaluate reconstructed curve on fine grid
    cbs_reconstructed = reconstruct_cb(sel_mus, sel_cbs, mus_fine)
    residuals = DISCOCB .- cbs_reconstructed

    # 3. Compute metrics
    clean_res = filter(!isnan, residuals)
    max_abs_err = maximum(abs.(clean_res))
    rms_err = sqrt(mean(clean_res.^2))

    @printf("  Original μ points  : %d\n", length(mus_fine))
    @printf("  Selected μ nodes   : %d\n", length(sel_mus))
    println("  Selected μ values  : ", round.(sel_mus, digits=3))
    @printf("  Achieved Max Error : %.4f m/s\n", max_abs_err)
    @printf("  Achieved RMS Error : %.4f m/s\n", rms_err)

    # ---------------- PLOTTING ----------------
    ax_top.plot(mus_fine, DISCOCB, color="black", lw=2.0, label="True DISCO CB(μ)")
    ax_top.plot(mus_fine, cbs_reconstructed, color="tab:red", ls="--", lw=1.5, label="Piecewise Linear ($(length(sel_mus)) nodes)")
    ax_top.scatter(sel_mus, sel_cbs, color="tab:red", s=35, zorder=5, label="Selected μ Nodes")

    for (m_val, c_val) in zip(sel_mus, sel_cbs)
        ax_top.annotate(@sprintf("%.2f", m_val), (m_val, c_val), textcoords="offset points", 
                        xytext=(0, 6), ha="center", fontsize=8, color="tab:red", fontweight="bold")
    end

    ax_bot.plot(mus_fine, residuals, color="tab:blue", lw=1.2)
    ax_bot.axhline(0.0, color="black", ls="-", lw=0.8, alpha=0.7)
    ax_bot.axhline(tol_ms, color="tab:red", ls=":", lw=1.2, label="Tolerance (±$(tol_ms) m/s)")
    ax_bot.axhline(-tol_ms, color="tab:red", ls=":", lw=1.2)

    title_str = replace(target_line, "_" => " ")
    idx = findfirst('I', title_str)
    line_title = isnothing(idx) ? title_str : title_str[1:idx-1] * " " * title_str[idx:end] * " Å"
    ax_top.set_title(line_title, fontsize=12, pad=8)

    for ax in [ax_top, ax_bot]
        ax.grid(true, alpha=0.3)
        ax.tick_params(axis="both", labelsize=11)
        ax.set_xlim(1.02, 0.0)  # Inverted μ axis (center μ=1.0 on left -> limb μ=0.0 on right)
    end

    ax_bot.set_xlabel("μ", fontsize=12)

    if col_idx == 1
        ax_top.set_ylabel("Convective Blueshift (m/s)", fontsize=11)
        ax_bot.set_ylabel("Residual (m/s)", fontsize=11)
        
        ax_top.legend(loc="upper left", fontsize=8.5, frameon=true, framealpha=0.85)
        ax_bot.legend(loc="upper right", fontsize=8.5, frameon=true, framealpha=0.85)
    end
end

out_fig = "combined_disco_cb_simplification_validation.png"
plt.savefig(out_fig, dpi=600, bbox_inches="tight")
println("\n=================================================================")
println(" Plot saved successfully to: ", out_fig)
println("=================================================================")