# Print each blank-line separated block of a file as a REPL session.
for block in split(read(ARGS[1], String), r"\n\n+"; keepempty=false)
    code = strip(block)
    println("julia> ", replace(code, "\n" => "\n       "))
    try
        v = Core.eval(Main, Meta.parseall(code))
        if !endswith(code, ";") && v !== nothing
            Base.invokelatest(show, IOContext(stdout, :limit => true, :displaysize => (40, 100)), MIME("text/plain"), v)
            println()
        end
    catch e
        println("ERROR: ", first(Base.invokelatest(sprint, showerror, e), 600))
    end
    println()
end
