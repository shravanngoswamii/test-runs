using JuliaBUGS
for k in (:pumps, :kidney, :magnesium, :bones, :lsat)
    println("==== ", k)
    show(stdout, MIME"text/plain"(), JuliaBUGS.BUGSModelDef(JuliaBUGS.BUGSExamples.VOLUME_1[k].model_def))
    println()
end
