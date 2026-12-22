function t(f, label)
    r = try
        string("ok  ", first(replace(repr(f(); context=:limit => true), "\n" => " "), 230))
    catch e
        string("ERR ", first(replace(sprint(showerror, e), "\n" => " "), 230))
    end
    println(rpad(label, 50), r)
end
