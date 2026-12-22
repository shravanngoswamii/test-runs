# Print each blank-line separated block of a file as a REPL session.
for block in split(read(ARGS[1], String), r"\n\n+"; keepempty=false)
    code = strip(block)
    println("julia> ", replace(code, "\n" => "\n       "))
    try
        v = nothing
        ex = Meta.parseall(code)
        v = Core.eval(Main, ex)
        endswith(code, ";") || v === nothing || (show(IOContext(stdout, :limit => true, :displaysize => (30, 100)), MIME("text/plain"), v); println())
    catch e
        println("ERROR: ", sprint(showerror, e))
    end
    println()
end
