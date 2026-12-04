# Port of tests/test_rolling.py: the shared window rule.

const WINDOW = 12

"""Two strategies: B starts 20 months late, A misses one month."""
function gappy()
    idx = month_ends("2015-01-31", 60)
    a = allowmissing(0.8 .* GAPPY_BENCH .+ GAPPY_NOISE_A)
    b = allowmissing(1.2 .* GAPPY_BENCH .+ GAPPY_NOISE_B)
    b[1:20] .= missing
    a[41] = missing
    return frame(idx, "A" => a, "B" => b), bench_frame(idx, copy(GAPPY_BENCH); name = "Bench")
end

"""Column `name` of a rolling result on every date of `dates` (missing where it has no row)."""
function on_dates(result, dates, name)
    lookup = Dict(zip(result.Date, result[!, name]))
    return [get(lookup, d, missing) for d in dates]
end

@testset "rolling" begin
    t, bench = gappy()
    b = bench.Bench
    @testset "$rolling_fn matches $static_fn on full windows" for (rolling_fn, static_fn) in
            ((rolling_up_capture, up_capture), (rolling_down_capture, down_capture))
        rolled = rolling_fn(t, bench; window = WINDOW)
        for name in ("A", "B")
            got = on_dates(rolled, t.Date, name)
            for stop in WINDOW:nrow(t)
                rows = (stop - WINDOW + 1):stop
                window = t[rows, name]
                if any(ismissing, window)
                    @test ismissing(got[stop])
                else
                    @test approx(got[stop], static_fn(collect(window), b[rows]))
                end
            end
        end
    end

    spread = rolling_capture_spread(t, bench; window = WINDOW)
    up = rolling_up_capture(t, bench; window = WINDOW)
    down = rolling_down_capture(t, bench; window = WINDOW)
    for name in ("A", "B")
        expected = on_dates(up, t.Date, name) .- on_dates(down, t.Date, name)
        @test isequal(on_dates(spread, t.Date, name), expected)
    end
    keep = [any(!ismissing, r) for r in eachrow(hcat(on_dates(up, t.Date, "A") .- on_dates(down, t.Date, "A"),
                                                         on_dates(up, t.Date, "B") .- on_dates(down, t.Date, "B")))]
    @test spread.Date == t.Date[keep]

    @testset "omega matches static, benchmark mar = $use_benchmark" for use_benchmark in (false, true)
        mar = use_benchmark ? bench : 0.002
        rolled = rolling_omega_ratio(t; mar, window = WINDOW)
        for name in ("A", "B")
            got = on_dates(rolled, t.Date, name)
            for stop in WINDOW:nrow(t)
                rows = (stop - WINDOW + 1):stop
                window = t[rows, name]
                if any(ismissing, window)
                    @test ismissing(got[stop])
                else
                    expected = omega_ratio(collect(window); mar = use_benchmark ? b[rows] : 0.002)
                    @test approx(got[stop], expected)
                end
            end
        end
    end

    # A late starter needs a full window.
    first_valid = findfirst(!ismissing, rolling_up_capture(collect(t.B), b; window = WINDOW))
    @test first_valid == 20 + WINDOW

    # Omega without losses is missing everywhere: no rows.
    idx = month_ends("2020-01-31", 12)
    @test nrow(rolling_omega_ratio(frame(idx, "Up" => fill(0.01, 12)); mar = 0.0, window = 6)) == 0

    # A vector in gives a vector out, one value per row.
    a = collect(t.A)
    for fn in (rolling_up_capture, rolling_down_capture, rolling_capture_spread)
        out = fn(a, b; window = WINDOW)
        @test out isa AbstractVector && length(out) == 60
    end
    @test rolling_omega_ratio(a; mar = 0.0, window = WINDOW) isa AbstractVector
    beta_vector = rolling_beta(a, b; window = WINDOW)
    @test isequal(beta_vector, rolling_beta(t, bench; window = WINDOW).A)
end
