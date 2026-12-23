# Run a script's top-level blocks and print them as a REPL session would.
function repl(path)
    for block in split(read(path, String), "\n\n")
        code = strip(block)
        isempty(code) && continue
        println("julia> ", replace(code, "\n" => "\n       "))
        try
            val = Base.invokelatest(include_string, Main, String(code))
            if !endswith(code, ';') && val !== nothing
                Base.invokelatest(show, stdout, MIME"text/plain"(), val)
                println()
            end
        catch e
            println("ERROR: ", Base.invokelatest(sprint, showerror, e))
        end
        println()
    end
end
repl(ARGS[1])
