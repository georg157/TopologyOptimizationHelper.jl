# Analytic reference designs.

# Our proposed theoretical, near optimal solution to the system above
function Fabry_Perot_epsilon(L, x; λ = 1, n = round(2 * L / λ - 2))
    if x > L || x < 0 || abs(x - L / 2) < λ / 4
        return 1
    end

    d1 = λ / 4
    d12 = d1 / sqrt(12)
    period = d1 + d12

    for k in 0:n
        s_k = λ / 4 + k * period

        if s_k < abs(x - L / 2) <= s_k + d12
            return 12
        end
    end

    return 1
end
export Fabry_Perot_epsilon
