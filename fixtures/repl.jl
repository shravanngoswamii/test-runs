# Run a script's top-level statements and print them as a REPL session would.
function repl(path)
    src = read(path, String)
    for block in split(src, "\n\n")
        code = strip(block)
        isempty(code) && continue
        println("julia> ", replace(code, "\n" => "\n       "))
        try
            val = Core.eval(Main, Meta.parseall(code))
            if !endswith(code, ';') && val !== nothing
                show(stdout, MIME"text/plain"(), val)
                println()
            end
        catch e
            println("ERROR: ", sprint(showerror, e))
        end
        println()
    end
end
repl(ARGS[1])
