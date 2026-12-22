function t(f, label)
    r = try
        string("ok  ", first(replace(repr(f(); context=:limit => true), "\n" => " "), 260))
    catch e
        string("ERR ", first(replace(sprint(showerror, e), "\n" => " "), 260))
    end
    println(rpad(label, 48), r)
end
