/-! Written by `scripts/dsl/typing_table.py` from Triton 3.7.1; not edited by hand.

`#` starts the table of one operation, `|` lists its columns, `=` gives the text
of a code, and `>` is a row: an operand and one code for each column. `-` means
that Triton rejects the kernel, `!` that it compiles only where the optimizer
removes the operation, `~` that it was not run because Python would need too
much memory. -/
namespace VeriTile.Tests.TypingRules

def typingTables : String := "
# add
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | addi i1
= ab int8 | addi i8
= ac int16 | addi i16
= ad int32 | addi i32
= ae int64 | addi i64
= af uint8 | addi i8
= ag uint16 | addi i16
= ah uint32 | addi i32
= ai uint64 | addi i64
= aj fp16 | addf f16
= ak fp32 | addf f32
= al fp64 | addf f64
= am *int32 | addptr *i32
= an *fp32 | addptr *f32
= ao bf16 | addf bf16
= ap K int:2
= aq K int:1
= ar K int:0
= as K int:101
= at K int:201
= au K int:-199
= av K int:40001
= aw K int:70001
= ax K int:3000000001
= ay K int:-2999999999
= az K int:1099511627777
= aA K int:9223372036854775809
= aB K int:18446744073709551617
= aC K float:3ff0000000000000
= aD K float:3ff8000000000000
= aE K float:3fe0000000000000
= aF K float:7e37e43c8800759c
= aG K int:-1
= aH K int:100
= aI K int:200
= aJ K int:-200
= aK K int:40000
= aL K int:70000
= aM K int:3000000000
= aN K int:-3000000000
= aO K int:1099511627776
= aP K int:9223372036854775808
= aQ K int:18446744073709551616
= aR K float:0000000000000000
= aS K float:bfe0000000000000
= aT K float:37a16c262777579c
= aU K int:-2
= aV K int:99
= aW K int:199
= aX K int:-201
= aY K int:39999
= aZ K int:69999
= a0 K int:2999999999
= a1 K int:-3000000001
= a2 K int:1099511627775
= a3 K int:9223372036854775807
= a4 K int:18446744073709551615
= a5 K float:bff0000000000000
= a6 K float:bff8000000000000
= a7 K int:300
= a8 K int:-100
= a9 K int:40100
= ba K int:70100
= bb K int:3000000100
= bc K int:-2999999900
= bd K int:1099511627876
= be K int:9223372036854775908
= bf K int:18446744073709551716
= bg K float:4059000000000000
= bh K float:4059200000000000
= bi K float:4058e00000000000
= bj K int:400
= bk K int:40200
= bl K int:70200
= bm K int:3000000200
= bn K int:-2999999800
= bo K int:1099511627976
= bp K int:9223372036854776008
= bq K int:18446744073709551816
= br K float:4069000000000000
= bs K float:4069100000000000
= bt K float:4068f00000000000
= bu K int:-400
= bv K int:39800
= bw K int:69800
= bx K int:2999999800
= by K int:-3000000200
= bz K int:1099511627576
= bA K int:9223372036854775608
= bB K int:18446744073709551416
= bC K float:c069000000000000
= bD K float:c068f00000000000
= bE K float:c069100000000000
= bF K int:80000
= bG K int:110000
= bH K int:3000040000
= bI K int:-2999960000
= bJ K int:1099511667776
= bK K int:9223372036854815808
= bL K int:18446744073709591616
= bM K float:40e3880000000000
= bN K float:40e3881000000000
= bO K float:40e387f000000000
= bP K int:140000
= bQ K int:3000070000
= bR K int:-2999930000
= bS K int:1099511697776
= bT K int:9223372036854845808
= bU K int:18446744073709621616
= bV K float:40f1170000000000
= bW K float:40f1170800000000
= bX K float:40f116f800000000
= bY K int:6000000000
= bZ K int:1102511627776
= b0 K int:9223372039854775808
= b1 K int:18446744076709551616
= b2 K float:41e65a0bc0000000
= b3 K float:41e65a0bc0100000
= b4 K float:41e65a0bbff00000
= b5 K int:-6000000000
= b6 K int:1096511627776
= b7 K int:9223372033854775808
= b8 K int:18446744070709551616
= b9 K float:c1e65a0bc0000000
= ca K float:c1e65a0bbff00000
= cb K float:c1e65a0bc0100000
= cc K int:2199023255552
= cd K int:9223373136366403584
= ce K int:18446745173221179392
= cf K float:4270000000000000
= cg K float:4270000000000800
= ch K float:426ffffffffff000
= ci K int:27670116110564327424
= cj K float:43e0000000000000
= ck K int:36893488147419103232
= cl K float:43f0000000000000
= cm K float:37b16c262777579c
= cn K float:7e47e43c8800759c
> int1 aaabacadaeafagahai----ajakakalaman--aaaaadadadadadadadadahaeaeai--akakakalal--
> int8 ababacadaeafagahai----ajakakalaman--abababababab------------------akakakalal--
> int16 acacacadaeacagahai----ajakakalaman--acacacacacacacac--------------akakakalal--
> int32 adadadadaeadadahai----ajakakalaman--adadadadadadadadadad----------akakakalal--
> int64 aeaeaeaeaeaeaeaeai----ajakakalaman--aeaeaeaeaeaeaeaeaeaeaeaeae----akakakalal--
> uint8 afafacadaeafagahai----ajakakalaman--afafafaf--afaf----------------akakakalal--
> uint16 agagagadaeagagahai----ajakakalaman--agagagag--agag--ag------------akakakalal--
> uint32 ahahahahaeahahahai----ajakakalaman--ahahahah--ahah--ahahah--------akakakalal--
> uint64 aiaiaiaiaiaiaiaiai----ajakakalaman--aiaiaiai--aiai--aiaiai--aiai--akakakalal--
> fp8e4nv ------------------!!ajajakak!!------!!!!!!!!!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp8e5 ------------------aj!!ajakak!!------!!!!!!!!!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp16 ajajajajajajajajajajajajajakal------ajajajajajajajajajajajajajaj--ajajajajaj--
> bf16 akakakakakakakakakakakajaoakal------aoaoaoaoaoaoaoaoaoaoaoaoaoao--aoaoaoaoao--
> fp32 akakakakakakakakakakakakakakal------akakakakakakakakakakakakakak--akakakakak--
> fp64 alalalalalalalalal!!!!alalalal------alalalalalalalalalalalalalal--alalalalal--
> *int32 amamamamamamamamam------------------amamamamamamamamamamamamamam--------------
> *fp32 ananananananananan------------------anananananananananananananan--------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaabacadaeafagahai!!!!ajaoakalaman--apaqaqaparasatauavawaxayazaAaBaCaDaEaCaF--
> bool:0 aaabacadaeafagahai!!!!ajaoakalaman--aqararaqaGaHaIaJaKaLaMaNaOaPaQaRaEaSaTaF--
> int:0 adabacadaeafagahai!!!!ajaoakalaman--aqararaqaGaHaIaJaKaLaMaNaOaPaQaRaEaSaTaF--
> int:1 adabacadaeafagahai!!!!ajaoakalaman--apaqaqaparasatauavawaxayazaAaBaCaDaEaCaF--
> int:-1 adabacadae--------!!!!ajaoakalaman--araGaGaraUaVaWaXaYaZa0a1a2a3a4a5aSa6a5aF--
> int:100 adabacadaeafagahai!!!!ajaoakalaman--asaHaHasaVaIa7a8a9babbbcbdbebfbgbhbibgaF--
> int:200 ad--acadaeafagahai!!!!ajaoakalaman--ataIaIataWa7bjarbkblbmbnbobpbqbrbsbtbraF--
> int:-200 ad--acadae--------!!!!ajaoakalaman--auaJaJauaXa8arbubvbwbxbybzbAbBbCbDbEbCaF--
> int:40000 ad----adae--agahai!!!!ajaoakalaman--avaKaKavaYa9bkbvbFbGbHbIbJbKbLbMbNbObMaF--
> int:70000 ad----adae----ahai!!!!ajaoakalaman--awaLaLawaZbablbwbGbPbQbRbSbTbUbVbWbXbVaF--
> int:3000000000 ah------ae----ahai!!!!ajaoakalaman--axaMaMaxa0bbbmbxbHbQbYarbZb0b1b2b3b4b2aF--
> int:-3000000000 ae------ae--------!!!!ajaoakalaman--ayaNaNaya1bcbnbybIbRarb5b6b7b8b9cacbb9aF--
> int:1099511627776 ae------ae------ai!!!!ajaoakalaman--azaOaOaza2bdbobzbJbSbZb6cccdcecfcgchcfaF--
> int:9223372036854775808 ai--------------ai!!!!ajaoakalaman--aAaPaPaAa3bebpbAbKbTb0b7cdaQcicjcjcjcjaF--
> int:18446744073709551616 ------------------------------------aBaQaQaBa4bfbqbBbLbUb1b8cecickclclclclaF--
> float:0000000000000000 akakakakakakakakak!!!!ajaoakal------aCaRaRaCa5bgbrbCbMbVb2b9cfcjclaRaEaSaTaF--
> float:3fe0000000000000 akakakakakakakakak!!!!ajaoakal------aDaEaEaDaSbhbsbDbNbWb3cacgcjclaEaCaRaEaF--
> float:bfe0000000000000 akakakakakakakakak!!!!ajaoakal------aEaSaSaEa6bibtbEbObXb4cbchcjclaSaRa5aSaF--
> float:37a16c262777579c alalalalalalalalal!!!!ajaoakal------aCaTaTaCa5bgbrbCbMbVb2b9cfcjclaTaEaScmaF--
> float:7e37e43c8800759c alalalalalalalalal!!!!ajaoakal------aFaFaFaFaFaFaFaFaFaFaFaFaFaFaFaFaFaFaFcn--
> none ------------------------------------------------------------------------------
# sub
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | subi i1
= ab int8 | subi i8
= ac int16 | subi i16
= ad int32 | subi i32
= ae int64 | subi i64
= af uint8 | subi i8
= ag uint16 | subi i16
= ah uint32 | subi i32
= ai uint64 | subi i64
= aj fp16 | subf f16
= ak fp32 | subf f32
= al fp64 | subf f64
= am fp8e4nv | subf f8E4M3FN
= an fp8e5 | subf f8E5M2
= ao bf16 | subf bf16
= ap *int32 | subi i1;addptr *i32
= aq *int32 | subi i8;addptr *i32
= ar *int32 | subi i16;addptr *i32
= as *int32 | subi i32;addptr *i32
= at *int32 | subi i64;addptr *i32
= au *fp32 | subi i1;addptr *f32
= av *fp32 | subi i8;addptr *f32
= aw *fp32 | subi i16;addptr *f32
= ax *fp32 | subi i32;addptr *f32
= ay *fp32 | subi i64;addptr *f32
= az K int:0
= aA K int:1
= aB K int:2
= aC K int:-99
= aD K int:-199
= aE K int:201
= aF K int:-39999
= aG K int:-69999
= aH K int:-2999999999
= aI K int:3000000001
= aJ K int:-1099511627775
= aK K int:-9223372036854775807
= aL K int:-18446744073709551615
= aM K float:3ff0000000000000
= aN K float:3fe0000000000000
= aO K float:3ff8000000000000
= aP K float:fe37e43c8800759c
= aQ K int:-1
= aR K int:-100
= aS K int:-200
= aT K int:200
= aU K int:-40000
= aV K int:-70000
= aW K int:-3000000000
= aX K int:3000000000
= aY K int:-1099511627776
= aZ K int:-9223372036854775808
= a0 K int:-18446744073709551616
= a1 K float:0000000000000000
= a2 K float:bfe0000000000000
= a3 K float:b7a16c262777579c
= a4 K int:-2
= a5 K int:-101
= a6 K int:-201
= a7 K int:199
= a8 K int:-40001
= a9 K int:-70001
= ba K int:-3000000001
= bb K int:2999999999
= bc K int:-1099511627777
= bd K int:-9223372036854775809
= be K int:-18446744073709551617
= bf K float:bff0000000000000
= bg K float:bff8000000000000
= bh K int:99
= bi K int:100
= bj K int:101
= bk K int:300
= bl K int:-39900
= bm K int:-69900
= bn K int:-2999999900
= bo K int:3000000100
= bp K int:-1099511627676
= bq K int:-9223372036854775708
= br K int:-18446744073709551516
= bs K float:4059000000000000
= bt K float:4058e00000000000
= bu K float:4059200000000000
= bv K int:400
= bw K int:-39800
= bx K int:-69800
= by K int:-2999999800
= bz K int:3000000200
= bA K int:-1099511627576
= bB K int:-9223372036854775608
= bC K int:-18446744073709551416
= bD K float:4069000000000000
= bE K float:4068f00000000000
= bF K float:4069100000000000
= bG K int:-300
= bH K int:-400
= bI K int:-40200
= bJ K int:-70200
= bK K int:-3000000200
= bL K int:2999999800
= bM K int:-1099511627976
= bN K int:-9223372036854776008
= bO K int:-18446744073709551816
= bP K float:c069000000000000
= bQ K float:c069100000000000
= bR K float:c068f00000000000
= bS K int:39999
= bT K int:40000
= bU K int:40001
= bV K int:39900
= bW K int:39800
= bX K int:40200
= bY K int:-30000
= bZ K int:-2999960000
= b0 K int:3000040000
= b1 K int:-1099511587776
= b2 K int:-9223372036854735808
= b3 K int:-18446744073709511616
= b4 K float:40e3880000000000
= b5 K float:40e387f000000000
= b6 K float:40e3881000000000
= b7 K int:69999
= b8 K int:70000
= b9 K int:70001
= ca K int:69900
= cb K int:69800
= cc K int:70200
= cd K int:30000
= ce K int:-2999930000
= cf K int:3000070000
= cg K int:-1099511557776
= ch K int:-9223372036854705808
= ci K int:-18446744073709481616
= cj K float:40f1170000000000
= ck K float:40f116f800000000
= cl K float:40f1170800000000
= cm K int:2999999900
= cn K int:2999960000
= co K int:2999930000
= cp K int:6000000000
= cq K int:-1096511627776
= cr K int:-9223372033854775808
= cs K int:-18446744070709551616
= ct K float:41e65a0bc0000000
= cu K float:41e65a0bbff00000
= cv K float:41e65a0bc0100000
= cw K int:-3000000100
= cx K int:-3000040000
= cy K int:-3000070000
= cz K int:-6000000000
= cA K int:-1102511627776
= cB K int:-9223372039854775808
= cC K int:-18446744076709551616
= cD K float:c1e65a0bc0000000
= cE K float:c1e65a0bc0100000
= cF K float:c1e65a0bbff00000
= cG K int:1099511627775
= cH K int:1099511627776
= cI K int:1099511627777
= cJ K int:1099511627676
= cK K int:1099511627576
= cL K int:1099511627976
= cM K int:1099511587776
= cN K int:1099511557776
= cO K int:1096511627776
= cP K int:1102511627776
= cQ K int:-9223370937343148032
= cR K int:-18446742974197923840
= cS K float:4270000000000000
= cT K float:426ffffffffff000
= cU K float:4270000000000800
= cV K int:9223372036854775807
= cW K int:9223372036854775808
= cX K int:9223372036854775809
= cY K int:9223372036854775708
= cZ K int:9223372036854775608
= c0 K int:9223372036854776008
= c1 K int:9223372036854735808
= c2 K int:9223372036854705808
= c3 K int:9223372033854775808
= c4 K int:9223372039854775808
= c5 K int:9223370937343148032
= c6 K float:43e0000000000000
= c7 K int:18446744073709551615
= c8 K int:18446744073709551616
= c9 K int:18446744073709551617
= da K int:18446744073709551516
= db K int:18446744073709551416
= dc K int:18446744073709551816
= dd K int:18446744073709511616
= de K int:18446744073709481616
= df K int:18446744070709551616
= dg K int:18446744076709551616
= dh K int:18446742974197923840
= di K float:43f0000000000000
= dj K float:c059000000000000
= dk K float:c0e3880000000000
= dl K float:c0f1170000000000
= dm K float:c270000000000000
= dn K float:c3e0000000000000
= do K float:c3f0000000000000
= dp K float:c058e00000000000
= dq K float:c0e387f000000000
= dr K float:c0f116f800000000
= ds K float:c26ffffffffff000
= dt K float:c059200000000000
= du K float:c0e3881000000000
= dv K float:c0f1170800000000
= dw K float:c270000000000800
= dx K float:37a16c262777579c
= dy K float:7e37e43c8800759c
> int1 aaabacadaeafagahai----ajakakal------aaaaadadadadadadadadahaeaeai--akakakalal--
> int8 ababacadaeafagahai----ajakakal------abababababab------------------akakakalal--
> int16 acacacadaeacagahai----ajakakal------acacacacacacacac--------------akakakalal--
> int32 adadadadaeadadahai----ajakakal------adadadadadadadadadad----------akakakalal--
> int64 aeaeaeaeaeaeaeaeai----ajakakal------aeaeaeaeaeaeaeaeaeaeaeaeae----akakakalal--
> uint8 afafacadaeafagahai----ajakakal------afafafaf--afaf----------------akakakalal--
> uint16 agagagadaeagagahai----ajakakal------agagagag--agag--ag------------akakakalal--
> uint32 ahahahahaeahahahai----ajakakal------ahahahah--ahah--ahahah--------akakakalal--
> uint64 aiaiaiaiaiaiaiaiai----ajakakal------aiaiaiai--aiai--aiaiai--aiai--akakakalal--
> fp8e4nv ------------------!!ajajakak!!------!!amam!!!!!!!!!!!!!!!!!!!!!!--am!!!!!!!!--
> fp8e5 ------------------aj!!ajakak!!------!!anan!!!!!!!!!!!!!!!!!!!!!!--an!!!!!!!!--
> fp16 ajajajajajajajajajajajajajakal------ajajajajajajajajajajajajajaj--ajajajajaj--
> bf16 akakakakakakakakakakakajaoakal------aoaoaoaoaoaoaoaoaoaoaoaoaoao--aoaoaoaoao--
> fp32 akakakakakakakakakakakakakakal------akakakakakakakakakakakakakak--akakakakak--
> fp64 alalalalalalalalal!!!!alalalal------alalalalalalalalalalalalalal--alalalalal--
> *int32 apaqarasataqarasat------------------apapasasasasasasasasasatatat--------------
> *fp32 auavawaxayavawaxay------------------auauaxaxaxaxaxaxaxaxaxayayay--------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaabacadaeafagahai!!!!ajaoakal------azaAaAazaBaCaDaEaFaGaHaIaJaKaLaMaNaOaMaP--
> bool:0 aaabacadaeafagahai!!!!ajaoakal------aQazazaQaAaRaSaTaUaVaWaXaYaZa0a1a2aNa3aP--
> int:0 adabacadaeafagahai!!!!ajaoakal------aQazazaQaAaRaSaTaUaVaWaXaYaZa0a1a2aNa3aP--
> int:1 adabacadaeafagahai!!!!ajaoakal------azaAaAazaBaCaDaEaFaGaHaIaJaKaLaMaNaOaMaP--
> int:-1 adabacadae--------!!!!ajaoakal------a4aQaQa4aza5a6a7a8a9babbbcbdbebfbga2bfaP--
> int:100 adabacadaeafagahai!!!!ajaoakal------bhbibibhbjazaRbkblbmbnbobpbqbrbsbtbubsaP--
> int:200 ad--acadaeafagahai!!!!ajaoakal------a7aTaTa7aEbiazbvbwbxbybzbAbBbCbDbEbFbDaP--
> int:-200 ad--acadae--------!!!!ajaoakal------a6aSaSa6aDbGbHazbIbJbKbLbMbNbObPbQbRbPaP--
> int:40000 ad----adae--agahai!!!!ajaoakal------bSbTbTbSbUbVbWbXazbYbZb0b1b2b3b4b5b6b4aP--
> int:70000 ad----adae----ahai!!!!ajaoakal------b7b8b8b7b9cacbcccdazcecfcgchcicjckclcjaP--
> int:3000000000 ah------ae----ahai!!!!ajaoakal------bbaXaXbbaIcmbLbzcncoazcpcqcrcsctcucvctaP--
> int:-3000000000 ae------ae--------!!!!ajaoakal------baaWaWbaaHcwbKbycxcyczazcAcBcCcDcEcFcDaP--
> int:1099511627776 ae------ae------ai!!!!ajaoakal------cGcHcHcGcIcJcKcLcMcNcOcPazcQcRcScTcUcSaP--
> int:9223372036854775808 ai--------------ai!!!!ajaoakal------cVcWcWcVcXcYcZc0c1c2c3c4c5azaZc6c6c6c6aP--
> int:18446744073709551616 ------------------------------------c7c8c8c7c9dadbdcdddedfdgdhcWazdidididiaP--
> float:0000000000000000 akakakakakakakakak!!!!ajaoakal------bfa1a1bfaMdjbPbDdkdlcDctdmdndoa1a2aNa3aP--
> float:3fe0000000000000 akakakakakakakakak!!!!ajaoakal------a2aNaNa2aOdpbRbFdqdrcFcvdsdndoaNa1aMaNaP--
> float:bfe0000000000000 akakakakakakakakak!!!!ajaoakal------bga2a2bgaNdtbQbEdudvcEcudwdndoa2bfa1a2aP--
> float:37a16c262777579c alalalalalalalalal!!!!ajaoakal------bfdxdxbfaMdjbPbDdkdlcDctdmdndodxa2aNa1aP--
> float:7e37e43c8800759c alalalalalalalalal!!!!ajaoakal------dydydydydydydydydydydydydydydydydydydya1--
> none ------------------------------------------------------------------------------
# mul
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | muli i1
= ab int8 | extui i1 i8;muli i8
= ac int16 | extui i1 i16;muli i16
= ad int32 | extui i1 i32;muli i32
= ae int64 | extui i1 i64;muli i64
= af uint8 | extui i1 i8;muli i8
= ag uint16 | extui i1 i16;muli i16
= ah uint32 | extui i1 i32;muli i32
= ai uint64 | extui i1 i64;muli i64
= aj fp16 | uitofp i1 f16;mulf f16
= ak fp32 | uitofp i1 f32;extf bf16 f32;mulf f32
= al fp32 | uitofp i1 f32;mulf f32
= am fp64 | uitofp i1 f64;mulf f64
= an int8 | muli i8
= ao int16 | extsi i8 i16;muli i16
= ap int32 | extsi i8 i32;muli i32
= aq int64 | extsi i8 i64;muli i64
= ar uint8 | muli i8
= as uint16 | extsi i8 i16;muli i16
= at uint32 | extsi i8 i32;muli i32
= au uint64 | extsi i8 i64;muli i64
= av fp16 | sitofp i8 f16;mulf f16
= aw fp32 | sitofp i8 f32;extf bf16 f32;mulf f32
= ax fp32 | sitofp i8 f32;mulf f32
= ay fp64 | sitofp i8 f64;mulf f64
= az int16 | muli i16
= aA int32 | extsi i16 i32;muli i32
= aB int64 | extsi i16 i64;muli i64
= aC int16 | extui i8 i16;muli i16
= aD uint16 | muli i16
= aE uint32 | extsi i16 i32;muli i32
= aF uint64 | extsi i16 i64;muli i64
= aG fp16 | sitofp i16 f16;mulf f16
= aH fp32 | sitofp i16 f32;extf bf16 f32;mulf f32
= aI fp32 | sitofp i16 f32;mulf f32
= aJ fp64 | sitofp i16 f64;mulf f64
= aK int32 | muli i32
= aL int64 | extsi i32 i64;muli i64
= aM int32 | extui i8 i32;muli i32
= aN int32 | extui i16 i32;muli i32
= aO uint32 | muli i32
= aP uint64 | extsi i32 i64;muli i64
= aQ fp16 | sitofp i32 f16;mulf f16
= aR fp32 | sitofp i32 f32;extf bf16 f32;mulf f32
= aS fp32 | sitofp i32 f32;mulf f32
= aT fp64 | sitofp i32 f64;mulf f64
= aU int64 | muli i64
= aV int64 | extui i8 i64;muli i64
= aW int64 | extui i16 i64;muli i64
= aX int64 | extui i32 i64;muli i64
= aY uint64 | muli i64
= aZ fp16 | sitofp i64 f16;mulf f16
= a0 fp32 | sitofp i64 f32;extf bf16 f32;mulf f32
= a1 fp32 | sitofp i64 f32;mulf f32
= a2 fp64 | sitofp i64 f64;mulf f64
= a3 uint16 | extui i8 i16;muli i16
= a4 uint32 | extui i8 i32;muli i32
= a5 uint64 | extui i8 i64;muli i64
= a6 fp16 | uitofp i8 f16;mulf f16
= a7 fp32 | uitofp i8 f32;extf bf16 f32;mulf f32
= a8 fp32 | uitofp i8 f32;mulf f32
= a9 fp64 | uitofp i8 f64;mulf f64
= ba uint32 | extui i16 i32;muli i32
= bb uint64 | extui i16 i64;muli i64
= bc fp16 | uitofp i16 f16;mulf f16
= bd fp32 | uitofp i16 f32;extf bf16 f32;mulf f32
= be fp32 | uitofp i16 f32;mulf f32
= bf fp64 | uitofp i16 f64;mulf f64
= bg uint64 | extui i32 i64;muli i64
= bh fp16 | uitofp i32 f16;mulf f16
= bi fp32 | uitofp i32 f32;extf bf16 f32;mulf f32
= bj fp32 | uitofp i32 f32;mulf f32
= bk fp64 | uitofp i32 f64;mulf f64
= bl fp16 | uitofp i64 f16;mulf f16
= bm fp32 | uitofp i64 f32;extf bf16 f32;mulf f32
= bn fp32 | uitofp i64 f32;mulf f32
= bo fp64 | uitofp i64 f64;mulf f64
= bp fp16 | fp_to_fp f8E4M3FN f16;fp_to_fp f8E5M2 f16;mulf f16
= bq fp16 | fp_to_fp f8E4M3FN f16;mulf f16
= br fp32 | fp_to_fp f8E4M3FN f32;extf bf16 f32;mulf f32
= bs fp32 | fp_to_fp f8E4M3FN f32;mulf f32
= bt fp8e4nv | truncf f32 f8E4M3FN;mulf f8E4M3FN
= bu fp16 | fp_to_fp f8E5M2 f16;fp_to_fp f8E4M3FN f16;mulf f16
= bv fp16 | fp_to_fp f8E5M2 f16;mulf f16
= bw fp32 | fp_to_fp f8E5M2 f32;extf bf16 f32;mulf f32
= bx fp32 | fp_to_fp f8E5M2 f32;mulf f32
= by fp8e5 | truncf f32 f8E5M2;mulf f8E5M2
= bz fp16 | mulf f16
= bA fp16 | extf bf16 f32;truncf f32 f16;mulf f16
= bB fp32 | extf f16 f32;mulf f32
= bC fp64 | extf f16 f32;extf f32 f64;mulf f64
= bD fp32 | extf bf16 f32;uitofp i1 f32;mulf f32
= bE fp32 | extf bf16 f32;sitofp i8 f32;mulf f32
= bF fp32 | extf bf16 f32;sitofp i16 f32;mulf f32
= bG fp32 | extf bf16 f32;sitofp i32 f32;mulf f32
= bH fp32 | extf bf16 f32;sitofp i64 f32;mulf f32
= bI fp32 | extf bf16 f32;uitofp i8 f32;mulf f32
= bJ fp32 | extf bf16 f32;uitofp i16 f32;mulf f32
= bK fp32 | extf bf16 f32;uitofp i32 f32;mulf f32
= bL fp32 | extf bf16 f32;uitofp i64 f32;mulf f32
= bM fp32 | extf bf16 f32;fp_to_fp f8E4M3FN f32;mulf f32
= bN fp32 | extf bf16 f32;fp_to_fp f8E5M2 f32;mulf f32
= bO bf16 | mulf bf16
= bP fp32 | extf bf16 f32;mulf f32
= bQ fp64 | extf bf16 f32;extf f32 f64;mulf f64
= bR fp32 | mulf f32
= bS fp64 | extf f32 f64;mulf f64
= bT fp64 | mulf f64
= bU K int:1
= bV K int:0
= bW K int:-1
= bX K int:100
= bY K int:200
= bZ K int:-200
= b0 K int:40000
= b1 K int:70000
= b2 K int:3000000000
= b3 K int:-3000000000
= b4 K int:1099511627776
= b5 K int:9223372036854775808
= b6 K int:18446744073709551616
= b7 K float:0000000000000000
= b8 K float:3fe0000000000000
= b9 K float:bfe0000000000000
= ca K float:37a16c262777579c
= cb K float:7e37e43c8800759c
= cc K float:8000000000000000
= cd K int:-100
= ce K int:-40000
= cf K int:-70000
= cg K int:-1099511627776
= ch K int:-9223372036854775808
= ci K int:-18446744073709551616
= cj K float:b7a16c262777579c
= ck K float:fe37e43c8800759c
= cl K int:10000
= cm K int:20000
= cn K int:-20000
= co K int:4000000
= cp K int:7000000
= cq K int:300000000000
= cr K int:-300000000000
= cs K int:109951162777600
= ct K int:922337203685477580800
= cu K int:1844674407370955161600
= cv K float:4049000000000000
= cw K float:c049000000000000
= cx K float:380b38fb9daa78e4
= cy K float:7ea2aa4f4a405be2
= cz K int:8000000
= cA K int:14000000
= cB K int:600000000000
= cC K int:-600000000000
= cD K int:219902325555200
= cE K int:3689348814741910323200
= cF K float:4059000000000000
= cG K float:c059000000000000
= cH K float:381b38fb9daa78e4
= cI K float:7eb2aa4f4a405be2
= cJ K int:-8000000
= cK K int:-14000000
= cL K int:-219902325555200
= cM K int:-1844674407370955161600
= cN K int:-3689348814741910323200
= cO K float:b81b38fb9daa78e4
= cP K float:feb2aa4f4a405be2
= cQ K int:1600000000
= cR K int:2800000000
= cS K int:120000000000000
= cT K int:-120000000000000
= cU K int:43980465111040000
= cV K int:368934881474191032320000
= cW K int:737869762948382064640000
= cX K float:40d3880000000000
= cY K float:c0d3880000000000
= cZ K float:38954484932d2e72
= c0 K float:7f2d2a1be4048f91
= c1 K int:4900000000
= c2 K int:210000000000000
= c3 K int:-210000000000000
= c4 K int:76965813944320000
= c5 K int:645636042579834306560000
= c6 K int:1291272085159668613120000
= c7 K float:40e1170000000000
= c8 K float:c0e1170000000000
= c9 K float:38a29bf400c788a4
= da K float:7f3984d86783fd9f
= db K int:9000000000000000000
= dc K int:-9000000000000000000
= dd K int:3298534883328000000000
= de K int:27670116110564327424000000000
= df K int:55340232221128654848000000000
= dg K float:41d65a0bc0000000
= dh K float:c1d65a0bc0000000
= di K float:399856c1984e1cbf
= dj K float:7ff0000000000000
= dk K int:-3298534883328000000000
= dl K int:-27670116110564327424000000000
= dm K int:-55340232221128654848000000000
= dn K float:b99856c1984e1cbf
= do K float:fff0000000000000
= dp K int:1208925819614629174706176
= dq K int:10141204801825835211973625643008
= dr K int:20282409603651670423947251286016
= ds K float:4260000000000000
= dt K float:c260000000000000
= du K float:3a216c262777579c
= dv K int:85070591730234615865843651857942052864
= dw K int:170141183460469231731687303715884105728
= dx K float:43d0000000000000
= dy K float:c3d0000000000000
= dz K float:3b916c262777579c
= dA K int:340282366920938463463374607431768211456
= dB K float:43e0000000000000
= dC K float:c3e0000000000000
= dD K float:3ba16c262777579c
= dE K float:3fd0000000000000
= dF K float:bfd0000000000000
= dG K float:37916c262777579c
= dH K float:7e27e43c8800759c
= dI K float:b7916c262777579c
= dJ K float:fe27e43c8800759c
= dK K float:2f52f8ac174d6122
= dL K float:75ea03fde214caf0
> int1 aaabacadaeafagahai----ajakalam------aaaaadadadadadadadadahaeaeai--alalalamam--
> int8 abanaoapaqarasatau----avawaxay------anananananan------------------axaxaxayay--
> int16 acaoazaAaBaCaDaEaF----aGaHaIaJ------azazazazazazazaz--------------aIaIaIaJaJ--
> int32 adapaAaKaLaMaNaOaP----aQaRaSaT------aKaKaKaKaKaKaKaKaKaK----------aSaSaSaTaT--
> int64 aeaqaBaLaUaVaWaXaY----aZa0a1a2------aUaUaUaUaUaUaUaUaUaUaUaUaU----a1a1a1a2a2--
> uint8 afaraCaMaVara3a4a5----a6a7a8a9------arararar--arar----------------a8a8a8a9a9--
> uint16 agasaDaNaWa3aDbabb----bcbdbebf------aDaDaDaD--aDaD--aD------------bebebebfbf--
> uint32 ahataEaOaXa4baaObg----bhbibjbk------aOaOaOaO--aOaO--aOaOaO--------bjbjbjbkbk--
> uint64 aiauaFaPaYa5bbbgaY----blbmbnbo------aYaYaYaY--aYaY--aYaYaY--aYaY--bnbnbnbobo--
> fp8e4nv ------------------!!bpbqbrbs!!------bt!!!!bt!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp8e5 ------------------bu!!bvbwbx!!------by!!!!by!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp16 ajavaGaQaZa6bcbhblbqbvbzbAbBbC------bzbzbzbzbzbzbzbzbzbzbzbzbzbz--bzbzbzbzbz--
> bf16 bDbEbFbGbHbIbJbKbLbMbNbAbObPbQ------bObObObObObObObObObObObObObO--bObObObObO--
> fp32 alaxaIaSa1a8bebjbnbsbxbBbPbRbS------bRbRbRbRbRbRbRbRbRbRbRbRbRbR--bRbRbRbRbR--
> fp64 amayaJaTa2a9bfbkbo!!!!bCbQbSbT------bTbTbTbTbTbTbTbTbTbTbTbTbTbT--bTbTbTbTbT--
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaanazaKaUaraDaOaYbtbybzbObRbT------bUbVbVbUbWbXbYbZb0b1b2b3b4b5b6b7b8b9cacb--
> bool:0 aaanazaKaUaraDaOaY!!!!bzbObRbT------bVbVbVbVbVbVbVbVbVbVbVbVbVbVbVb7b7ccb7b7--
> int:0 adanazaKaUaraDaOaY!!!!bzbObRbT------bVbVbVbVbVbVbVbVbVbVbVbVbVbVbVb7b7ccb7b7--
> int:1 adanazaKaUaraDaOaYbtbybzbObRbT------bUbVbVbUbWbXbYbZb0b1b2b3b4b5b6b7b8b9cacb--
> int:-1 adanazaKaU--------!!!!bzbObRbT------bWbVbVbWbUcdbZbYcecfb3b2cgchciccb9b8cjck--
> int:100 adanazaKaUaraDaOaY!!!!bzbObRbT------bXbVbVbXcdclcmcncocpcqcrcsctcub7cvcwcxcy--
> int:200 ad--azaKaUaraDaOaY!!!!bzbObRbT------bYbVbVbYbZcmb0ceczcAcBcCcDcucEb7cFcGcHcI--
> int:-200 ad--azaKaU--------!!!!bzbObRbT------bZbVbVbZbYcnceb0cJcKcCcBcLcMcNcccGcFcOcP--
> int:40000 ad----aKaU--aDaOaY!!!!bzbObRbT------b0bVbVb0cecoczcJcQcRcScTcUcVcWb7cXcYcZc0--
> int:70000 ad----aKaU----aOaY!!!!bzbObRbT------b1bVbVb1cfcpcAcKcRc1c2c3c4c5c6b7c7c8c9da--
> int:3000000000 ah------aU----aOaY!!!!bzbObRbT------b2bVbVb2b3cqcBcCcSc2dbdcdddedfb7dgdhdidj--
> int:-3000000000 ae------aU--------!!!!bzbObRbT------b3bVbVb3b2crcCcBcTc3dcdbdkdldmccdhdgdndo--
> int:1099511627776 ae------aU------aY!!!!bzbObRbT------b4bVbVb4cgcscDcLcUc4dddkdpdqdrb7dsdtdudj--
> int:9223372036854775808 ai--------------aY!!!!bzbObRbT------b5bVbVb5chctcucMcVc5dedldqdvdwb7dxdydzdj--
> int:18446744073709551616 ------------------------------------b6bVbVb6cicucEcNcWc6dfdmdrdwdAb7dBdCdDdj--
> float:0000000000000000 alaxaIaSa1a8bebjbn!!!!bzbObRbT------b7b7b7b7ccb7b7ccb7b7b7ccb7b7b7b7b7ccb7b7--
> float:3fe0000000000000 alaxaIaSa1a8bebjbn!!!!bzbObRbT------b8b7b7b8b9cvcFcGcXc7dgdhdsdxdBb7dEdFdGdH--
> float:bfe0000000000000 alaxaIaSa1a8bebjbn!!!!bzbObRbT------b9ccccb9b8cwcGcFcYc8dhdgdtdydCccdFdEdIdJ--
> float:37a16c262777579c amayaJaTa2a9bfbkbo!!!!bzbObRbT------cab7b7cacjcxcHcOcZc9didndudzdDb7dGdIdKdL--
> float:7e37e43c8800759c amayaJaTa2a9bfbkbo!!!!bzbObRbT------cbb7b7cbckcycIcPc0dadjdodjdjdjb7dHdJdLdj--
> none ------------------------------------------------------------------------------
# truediv
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa fp32 | uitofp i1 f32;uitofp i1 f32;divf f32
= ab fp32 | extui i1 i8;uitofp i8 f32;uitofp i8 f32;divf f32
= ac fp32 | extui i1 i16;uitofp i16 f32;uitofp i16 f32;divf f32
= ad fp32 | extui i1 i32;uitofp i32 f32;uitofp i32 f32;divf f32
= ae fp32 | extui i1 i64;uitofp i64 f32;uitofp i64 f32;divf f32
= af fp32 | uitofp i1 f32;extf f16 f32;divf f32
= ag fp32 | uitofp i1 f32;extf bf16 f32;divf f32
= ah fp32 | uitofp i1 f32;divf f32
= ai fp64 | uitofp i1 f64;divf f64
= aj fp32 | sitofp i8 f32;sitofp i8 f32;divf f32
= ak fp32 | extsi i8 i16;sitofp i16 f32;sitofp i16 f32;divf f32
= al fp32 | extsi i8 i32;sitofp i32 f32;sitofp i32 f32;divf f32
= am fp32 | extsi i8 i64;sitofp i64 f32;sitofp i64 f32;divf f32
= an fp32 | sitofp i8 f32;extf f16 f32;divf f32
= ao fp32 | sitofp i8 f32;extf bf16 f32;divf f32
= ap fp32 | sitofp i8 f32;divf f32
= aq fp64 | sitofp i8 f64;divf f64
= ar fp32 | sitofp i16 f32;sitofp i16 f32;divf f32
= as fp32 | extsi i16 i32;sitofp i32 f32;sitofp i32 f32;divf f32
= at fp32 | extsi i16 i64;sitofp i64 f32;sitofp i64 f32;divf f32
= au fp32 | sitofp i16 f32;extf f16 f32;divf f32
= av fp32 | sitofp i16 f32;extf bf16 f32;divf f32
= aw fp32 | sitofp i16 f32;divf f32
= ax fp64 | sitofp i16 f64;divf f64
= ay fp32 | sitofp i32 f32;sitofp i32 f32;divf f32
= az fp32 | extsi i32 i64;sitofp i64 f32;sitofp i64 f32;divf f32
= aA fp32 | sitofp i32 f32;extf f16 f32;divf f32
= aB fp32 | sitofp i32 f32;extf bf16 f32;divf f32
= aC fp32 | sitofp i32 f32;divf f32
= aD fp64 | sitofp i32 f64;divf f64
= aE fp32 | sitofp i64 f32;sitofp i64 f32;divf f32
= aF fp32 | sitofp i64 f32;extf f16 f32;divf f32
= aG fp32 | sitofp i64 f32;extf bf16 f32;divf f32
= aH fp32 | sitofp i64 f32;divf f32
= aI fp64 | sitofp i64 f64;divf f64
= aJ fp32 | uitofp i8 f32;uitofp i8 f32;divf f32
= aK fp32 | extui i8 i16;uitofp i16 f32;uitofp i16 f32;divf f32
= aL fp32 | extui i8 i32;uitofp i32 f32;uitofp i32 f32;divf f32
= aM fp32 | extui i8 i64;uitofp i64 f32;uitofp i64 f32;divf f32
= aN fp32 | uitofp i8 f32;extf f16 f32;divf f32
= aO fp32 | uitofp i8 f32;extf bf16 f32;divf f32
= aP fp32 | uitofp i8 f32;divf f32
= aQ fp64 | uitofp i8 f64;divf f64
= aR fp32 | uitofp i16 f32;uitofp i16 f32;divf f32
= aS fp32 | extui i16 i32;uitofp i32 f32;uitofp i32 f32;divf f32
= aT fp32 | extui i16 i64;uitofp i64 f32;uitofp i64 f32;divf f32
= aU fp32 | uitofp i16 f32;extf f16 f32;divf f32
= aV fp32 | uitofp i16 f32;extf bf16 f32;divf f32
= aW fp32 | uitofp i16 f32;divf f32
= aX fp64 | uitofp i16 f64;divf f64
= aY fp32 | uitofp i32 f32;uitofp i32 f32;divf f32
= aZ fp32 | extui i32 i64;uitofp i64 f32;uitofp i64 f32;divf f32
= a0 fp32 | uitofp i32 f32;extf f16 f32;divf f32
= a1 fp32 | uitofp i32 f32;extf bf16 f32;divf f32
= a2 fp32 | uitofp i32 f32;divf f32
= a3 fp64 | uitofp i32 f64;divf f64
= a4 fp32 | uitofp i64 f32;uitofp i64 f32;divf f32
= a5 fp32 | uitofp i64 f32;extf f16 f32;divf f32
= a6 fp32 | uitofp i64 f32;extf bf16 f32;divf f32
= a7 fp32 | uitofp i64 f32;divf f32
= a8 fp64 | uitofp i64 f64;divf f64
= a9 fp32 | fp_to_fp f8E4M3FN f32;extf f16 f32;divf f32
= ba fp32 | fp_to_fp f8E4M3FN f32;extf bf16 f32;divf f32
= bb fp32 | fp_to_fp f8E4M3FN f32;divf f32
= bc fp8e4nv | truncf f32 f8E4M3FN;divf f8E4M3FN
= bd fp32 | fp_to_fp f8E5M2 f32;extf f16 f32;divf f32
= be fp32 | fp_to_fp f8E5M2 f32;extf bf16 f32;divf f32
= bf fp32 | fp_to_fp f8E5M2 f32;divf f32
= bg fp8e5 | truncf f32 f8E5M2;divf f8E5M2
= bh fp32 | extf f16 f32;uitofp i1 f32;divf f32
= bi fp32 | extf f16 f32;sitofp i8 f32;divf f32
= bj fp32 | extf f16 f32;sitofp i16 f32;divf f32
= bk fp32 | extf f16 f32;sitofp i32 f32;divf f32
= bl fp32 | extf f16 f32;sitofp i64 f32;divf f32
= bm fp32 | extf f16 f32;uitofp i8 f32;divf f32
= bn fp32 | extf f16 f32;uitofp i16 f32;divf f32
= bo fp32 | extf f16 f32;uitofp i32 f32;divf f32
= bp fp32 | extf f16 f32;uitofp i64 f32;divf f32
= bq fp32 | extf f16 f32;fp_to_fp f8E4M3FN f32;divf f32
= br fp32 | extf f16 f32;fp_to_fp f8E5M2 f32;divf f32
= bs fp32 | extf f16 f32;extf f16 f32;divf f32
= bt fp32 | extf f16 f32;extf bf16 f32;divf f32
= bu fp32 | extf f16 f32;divf f32
= bv fp64 | extf f16 f32;extf f32 f64;divf f64
= bw fp32 | extf bf16 f32;uitofp i1 f32;divf f32
= bx fp32 | extf bf16 f32;sitofp i8 f32;divf f32
= by fp32 | extf bf16 f32;sitofp i16 f32;divf f32
= bz fp32 | extf bf16 f32;sitofp i32 f32;divf f32
= bA fp32 | extf bf16 f32;sitofp i64 f32;divf f32
= bB fp32 | extf bf16 f32;uitofp i8 f32;divf f32
= bC fp32 | extf bf16 f32;uitofp i16 f32;divf f32
= bD fp32 | extf bf16 f32;uitofp i32 f32;divf f32
= bE fp32 | extf bf16 f32;uitofp i64 f32;divf f32
= bF fp32 | extf bf16 f32;fp_to_fp f8E4M3FN f32;divf f32
= bG fp32 | extf bf16 f32;fp_to_fp f8E5M2 f32;divf f32
= bH fp32 | extf bf16 f32;extf f16 f32;divf f32
= bI fp32 | extf bf16 f32;extf bf16 f32;divf f32
= bJ fp32 | extf bf16 f32;divf f32
= bK fp64 | extf bf16 f32;extf f32 f64;divf f64
= bL fp32 | divf f32
= bM fp64 | extf f32 f64;divf f64
= bN fp64 | divf f64
= bO K float:3ff0000000000000
= bP K float:bff0000000000000
= bQ K float:3f847ae147ae147b
= bR K float:3f747ae147ae147b
= bS K float:bf747ae147ae147b
= bT K float:3efa36e2eb1c432d
= bU K float:3eedf5959efbba7c
= bV K float:3df6e80fe033c8c6
= bW K float:bdf6e80fe033c8c6
= bX K float:3d70000000000000
= bY K float:3c00000000000000
= bZ K float:3bf0000000000000
= b0 K float:4000000000000000
= b1 K float:c000000000000000
= b2 K float:483d6329f1c35ca5
= b3 K float:01a56e1fc2f8f359
= b4 K float:0000000000000000
= b5 K float:8000000000000000
= b6 K float:bf847ae147ae147b
= b7 K float:befa36e2eb1c432d
= b8 K float:beedf5959efbba7c
= b9 K float:bd70000000000000
= ca K float:bc00000000000000
= cb K float:bbf0000000000000
= cc K float:c83d6329f1c35ca5
= cd K float:81a56e1fc2f8f359
= ce K float:4059000000000000
= cf K float:c059000000000000
= cg K float:3fe0000000000000
= ch K float:bfe0000000000000
= ci K float:3f647ae147ae147b
= cj K float:3f5767dce434a9b1
= ck K float:3e61e54c672874db
= cl K float:be61e54c672874db
= cm K float:3dd9000000000000
= cn K float:3c69000000000000
= co K float:3c59000000000000
= cp K float:4069000000000000
= cq K float:c069000000000000
= cr K float:48a6f578c4e0a061
= cs K float:0210be08d0527e1d
= ct K float:3f6767dce434a9b1
= cu K float:3e71e54c672874db
= cv K float:be71e54c672874db
= cw K float:3de9000000000000
= cx K float:3c79000000000000
= cy K float:4079000000000000
= cz K float:c079000000000000
= cA K float:48b6f578c4e0a061
= cB K float:0220be08d0527e1d
= cC K float:bf6767dce434a9b1
= cD K float:bde9000000000000
= cE K float:bc79000000000000
= cF K float:bc69000000000000
= cG K float:c8b6f578c4e0a061
= cH K float:8220be08d0527e1d
= cI K float:40e3880000000000
= cJ K float:c0e3880000000000
= cK K float:3fe2492492492492
= cL K float:3eebf647612f3696
= cM K float:beebf647612f3696
= cN K float:3e63880000000000
= cO K float:3cf3880000000000
= cP K float:3ce3880000000000
= cQ K float:40f3880000000000
= cR K float:c0f3880000000000
= cS K float:4931efc659cf7d4c
= cT K float:029a28edc580e50e
= cU K float:40f1170000000000
= cV K float:c0f1170000000000
= cW K float:4085e00000000000
= cX K float:4075e00000000000
= cY K float:c075e00000000000
= cZ K float:3ffc000000000000
= c0 K float:3ef8777e75094fc3
= c1 K float:bef8777e75094fc3
= c2 K float:3e71170000000000
= c3 K float:3d01170000000000
= c4 K float:3cf1170000000000
= c5 K float:4101170000000000
= c6 K float:c101170000000000
= c7 K float:493f639b1d2b1b45
= c8 K float:02a6e3d00cd0c86c
= c9 K float:41e65a0bc0000000
= da K float:c1e65a0bc0000000
= db K float:417c9c3800000000
= dc K float:416c9c3800000000
= dd K float:c16c9c3800000000
= de K float:40f24f8000000000
= df K float:40e4ed2492492492
= dg K float:3f665a0bc0000000
= dh K float:3df65a0bc0000000
= di K float:3de65a0bc0000000
= dj K float:41f65a0bc0000000
= dk K float:c1f65a0bc0000000
= dl K float:4a3486de8697abec
= dm K float:039df006db9e5a21
= dn K float:c17c9c3800000000
= do K float:c0f24f8000000000
= dp K float:c0e4ed2492492492
= dq K float:bf665a0bc0000000
= dr K float:bdf65a0bc0000000
= ds K float:bde65a0bc0000000
= dt K float:ca3486de8697abec
= du K float:839df006db9e5a21
= dv K float:4270000000000000
= dw K float:c270000000000000
= dx K float:42047ae147ae147b
= dy K float:41f47ae147ae147b
= dz K float:c1f47ae147ae147b
= dA K float:417a36e2eb1c432d
= dB K float:416df5959efbba7c
= dC K float:4076e80fe033c8c6
= dD K float:c076e80fe033c8c6
= dE K float:3e80000000000000
= dF K float:3e70000000000000
= dG K float:4280000000000000
= dH K float:c280000000000000
= dI K float:4abd6329f1c35ca5
= dJ K float:04256e1fc2f8f359
= dK K float:43e0000000000000
= dL K float:c3e0000000000000
= dM K float:43747ae147ae147b
= dN K float:43647ae147ae147b
= dO K float:c3647ae147ae147b
= dP K float:42ea36e2eb1c432d
= dQ K float:42ddf5959efbba7c
= dR K float:41e6e80fe033c8c6
= dS K float:c1e6e80fe033c8c6
= dT K float:4160000000000000
= dU K float:43f0000000000000
= dV K float:c3f0000000000000
= dW K float:4c2d6329f1c35ca5
= dX K float:05956e1fc2f8f359
= dY K float:43847ae147ae147b
= dZ K float:c3747ae147ae147b
= d0 K float:42fa36e2eb1c432d
= d1 K float:42edf5959efbba7c
= d2 K float:41f6e80fe033c8c6
= d3 K float:c1f6e80fe033c8c6
= d4 K float:4170000000000000
= d5 K float:4400000000000000
= d6 K float:c400000000000000
= d7 K float:4c3d6329f1c35ca5
= d8 K float:05a56e1fc2f8f359
= d9 K float:bf647ae147ae147b
= ea K float:3eea36e2eb1c432d
= eb K float:3eddf5959efbba7c
= ec K float:3de6e80fe033c8c6
= ed K float:bde6e80fe033c8c6
= ee K float:3d60000000000000
= ef K float:3be0000000000000
= eg K float:482d6329f1c35ca5
= eh K float:01956e1fc2f8f359
= ei K float:beea36e2eb1c432d
= ej K float:beddf5959efbba7c
= ek K float:bd60000000000000
= el K float:bbe0000000000000
= em K float:c82d6329f1c35ca5
= en K float:81956e1fc2f8f359
= eo K float:37a16c262777579c
= ep K float:b7a16c262777579c
= eq K float:37364cfda3281e38
= er K float:37264cfda3281e38
= es K float:b7264cfda3281e38
= et K float:36ac8b8218854567
= eu K float:36a04fb80e030316
= ev K float:35a8f165e906996f
= ew K float:b5a8f165e906996f
= ex K float:35216c262777579c
= ey K float:33b16c262777579c
= ez K float:33a16c262777579c
= eA K float:37b16c262777579c
= eB K float:b7b16c262777579c
= eC K float:7e37e43c8800759c
= eD K float:fe37e43c8800759c
= eE K float:7dce94c85c298c4d
= eF K float:7dbe94c85c298c4d
= eG K float:fdbe94c85c298c4d
= eH K float:7d43926bc01a973b
= eI K float:7d365e32001e63b2
= eJ K float:7c411a2c2ebb054f
= eK K float:fc411a2c2ebb054f
= eL K float:7bb7e43c8800759c
= eM K float:7a47e43c8800759c
= eN K float:7a37e43c8800759c
= eO K float:7e47e43c8800759c
= eP K float:fe47e43c8800759c
= eQ K float:7ff0000000000000
> int1 aa--------abacadae----afagahai------aaaa----------------ad----ae--ahahahaiai--
> int8 --ajakalam------------anaoapaq------ajajajajajaj------------------apapapaqaq--
> int16 --akarasat------------auavawax------arararararararar--------------awawawaxax--
> int32 --alasayaz------------aAaBaCaD------ayayayayayayayayayay----------aCaCaCaDaD--
> int64 --amatazaE------------aFaGaHaI------aEaEaEaEaEaEaEaEaEaEaEaEaE----aHaHaHaIaI--
> uint8 ab--------aJaKaLaM----aNaOaPaQ------aJaJaJaJ--aJaJ----------------aPaPaPaQaQ--
> uint16 ac--------aKaRaSaT----aUaVaWaX------aRaRaRaR--aRaR--aR------------aWaWaWaXaX--
> uint32 ad--------aLaSaYaZ----a0a1a2a3------aYaYaYaY--aYaY--aYaYaY--------a2a2a2a3a3--
> uint64 ae--------aMaTaZa4----a5a6a7a8------a4a4a4a4--a4a4--a4a4a4--a4a4--a7a7a7a8a8--
> fp8e4nv ------------------!!!!a9babb!!------bc!!!!bc!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp8e5 ------------------!!!!bdbebf!!------bg!!!!bg!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp16 bhbibjbkblbmbnbobpbqbrbsbtbubv------bubububububububububububububu--bububububu--
> bf16 bwbxbybzbAbBbCbDbEbFbGbHbIbJbK------bJbJbJbJbJbJbJbJbJbJbJbJbJbJ--bJbJbJbJbJ--
> fp32 ahapawaCaHaPaWa2a7bbbfbubJbLbM------bLbLbLbLbLbLbLbLbLbLbLbLbLbL--bLbLbLbLbL--
> fp64 aiaqaxaDaIaQaXa3a8!!!!bvbKbMbN------bNbNbNbNbNbNbNbNbNbNbNbNbNbN--bNbNbNbNbN--
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaajarayaEaJaRaYa4!!!!bubJbLbN------bO----bObPbQbRbSbTbUbVbWbXbYbZ--b0b1b2b3--
> bool:0 aaajarayaEaJaRaYa4!!!!bubJbLbN------b4----b4b5b4b4b5b4b4b4b5b4b4b4--b4b5b4b4--
> int:0 --ajarayaEaJaRaYa4!!!!bubJbLbN------b4----b4b5b4b4b5b4b4b4b5b4b4b4--b4b5b4b4--
> int:1 --ajarayaEaJaRaYa4!!!!bubJbLbN------bO----bObPbQbRbSbTbUbVbWbXbYbZ--b0b1b2b3--
> int:-1 --ajarayaE--------!!!!bubJbLbN------bP----bPbOb6bSbRb7b8bWbVb9cacb--b1b0cccd--
> int:100 --ajarayaEaJaRaYa4!!!!bubJbLbN------ce----cecfbOcgchcicjckclcmcnco--cpcqcrcs--
> int:200 ----arayaEaJaRaYa4!!!!bubJbLbN------cp----cpcqb0bObPbRctcucvcwcxcn--cyczcAcB--
> int:-200 ----arayaE--------!!!!bubJbLbN------cq----cqcpb1bPbObScCcvcucDcEcF--czcycGcH--
> int:40000 ------ayaE--aRaYa4!!!!bubJbLbN------cI----cIcJcycpcqbOcKcLcMcNcOcP--cQcRcScT--
> int:70000 ------ayaE----aYa4!!!!bubJbLbN------cU----cUcVcWcXcYcZbOc0c1c2c3c4--c5c6c7c8--
> int:3000000000 ad------aE----aYa4!!!!bubJbLbN------c9----c9dadbdcdddedfbObPdgdhdi--djdkdldm--
> int:-3000000000 --------aE--------!!!!bubJbLbN------da----dac9dndddcdodpbPbOdqdrds--dkdjdtdu--
> int:1099511627776 --------aE------a4!!!!bubJbLbN------dv----dvdwdxdydzdAdBdCdDbOdEdF--dGdHdIdJ--
> int:9223372036854775808 ae--------------a4!!!!bubJbLbN------dK----dKdLdMdNdOdPdQdRdSdTbOcg--dUdVdWdX--
> int:18446744073709551616 ------------------------------------dU----dUdVdYdMdZd0d1d2d3d4b0bO--d5d6d7d8--
> float:0000000000000000 ahapawaCaHaPaWa2a7!!!!bubJbLbN------b4----b4b5b4b4b5b4b4b4b5b4b4b4--b4b5b4b4--
> float:3fe0000000000000 ahapawaCaHaPaWa2a7!!!!bubJbLbN------cg----cgchbRcid9eaebecedeebZef--bObPegeh--
> float:bfe0000000000000 ahapawaCaHaPaWa2a7!!!!bubJbLbN------ch----chcgbSd9cieiejedecekcbel--bPbOemen--
> float:37a16c262777579c aiaqaxaDaIaQaXa3a8!!!!bubJbLbN------eo----eoepeqereseteuevewexeyez--eAeBbOb4--
> float:7e37e43c8800759c aiaqaxaDaIaQaXa3a8!!!!bubJbLbN------eC----eCeDeEeFeGeHeIeJeKeLeMeN--eOePeQbO--
> none ------------------------------------------------------------------------------
# floordiv
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | divui i1
= ab uint8 | divui i8
= ac uint16 | divui i16
= ad uint32 | divui i32
= ae uint64 | divui i64
= af int8 | divsi i8
= ag int16 | divsi i16
= ah int32 | divsi i32
= ai int64 | divsi i64
= aj K int:1
= ak K int:-1
= al K int:0
= am K float:4000000000000000
= an K float:c000000000000000
= ao K float:483d6329f1c35ca5
= ap K float:0000000000000000
= aq K float:8000000000000000
= ar K float:c83d6329f1c35ca5
= as K float:bff0000000000000
= at K int:100
= au K int:-100
= av K float:4069000000000000
= aw K float:c069000000000000
= ax K float:48a6f578c4e0a061
= ay K int:200
= az K int:-200
= aA K int:2
= aB K float:4079000000000000
= aC K float:c079000000000000
= aD K float:48b6f578c4e0a061
= aE K int:-2
= aF K float:c8b6f578c4e0a061
= aG K int:40000
= aH K int:-40000
= aI K int:400
= aJ K float:40f3880000000000
= aK K float:c0f3880000000000
= aL K float:4931efc659cf7d4c
= aM K int:70000
= aN K int:-70000
= aO K int:700
= aP K int:350
= aQ K int:-350
= aR K float:4101170000000000
= aS K float:c101170000000000
= aT K float:493f639b1d2b1b45
= aU K int:3000000000
= aV K int:-3000000000
= aW K int:30000000
= aX K int:15000000
= aY K int:-15000000
= aZ K int:75000
= a0 K int:42857
= a1 K float:41f65a0bc0000000
= a2 K float:c1f65a0bc0000000
= a3 K float:4a3486de8697abec
= a4 K int:-30000000
= a5 K int:-75000
= a6 K int:-42858
= a7 K float:ca3486de8697abec
= a8 K int:1099511627776
= a9 K int:-1099511627776
= ba K int:10995116277
= bb K int:5497558138
= bc K int:-5497558139
= bd K int:27487790
= be K int:15707308
= bf K int:366
= bg K int:-367
= bh K float:4280000000000000
= bi K float:c280000000000000
= bj K float:4abd6329f1c35ca5
= bk K int:9223372036854775808
= bl K int:-9223372036854775808
= bm K int:92233720368547758
= bn K int:46116860184273879
= bo K int:-46116860184273880
= bp K int:230584300921369
= bq K int:131762457669353
= br K int:3074457345
= bs K int:-3074457346
= bt K int:8388608
= bu K float:43f0000000000000
= bv K float:c3f0000000000000
= bw K float:4c2d6329f1c35ca5
= bx K int:18446744073709551616
= by K int:-18446744073709551616
= bz K int:184467440737095516
= bA K int:-92233720368547759
= bB K int:461168601842738
= bC K int:263524915338707
= bD K int:6148914691
= bE K int:-6148914692
= bF K int:16777216
= bG K float:4400000000000000
= bH K float:c400000000000000
= bI K float:4c3d6329f1c35ca5
= bJ K float:3ff0000000000000
= bK K float:482d6329f1c35ca5
= bL K float:c82d6329f1c35ca5
= bM K float:7e37e43c8800759c
= bN K float:fe37e43c8800759c
= bO K float:7dce94c85c298c4d
= bP K float:7dbe94c85c298c4d
= bQ K float:fdbe94c85c298c4d
= bR K float:7d43926bc01a973b
= bS K float:7d365e32001e63b2
= bT K float:7c411a2c2ebb054f
= bU K float:fc411a2c2ebb054f
= bV K float:7bb7e43c8800759c
= bW K float:7a47e43c8800759c
= bX K float:7a37e43c8800759c
= bY K float:7e47e43c8800759c
= bZ K float:fe47e43c8800759c
= b0 K float:7ff0000000000000
> int1 aa--------abacadae------------------aaaa----------------ad----ae--------------
> int8 --afagahai--------------------------afafafafafaf------------------------------
> int16 --agagahai--------------------------agagagagagagagag--------------------------
> int32 --ahahahai--------------------------ahahahahahahahahahah----------------------
> int64 --aiaiaiai--------------------------aiaiaiaiaiaiaiaiaiaiaiaiai----------------
> uint8 ab--------abacadae------------------abababab--abab----------------------------
> uint16 ac--------acacadae------------------acacacac--acac--ac------------------------
> uint32 ad--------adadadae------------------adadadad--adad--adadad--------------------
> uint64 ae--------aeaeaeae------------------aeaeaeae--aeae--aeaeae--aeae--------------
> fp8e4nv ------------------------------------------------------------------------------
> fp8e5 ------------------------------------------------------------------------------
> fp16 ------------------------------------------------------------------------------
> bf16 ------------------------------------------------------------------------------
> fp32 ------------------------------------------------------------------------------
> fp64 ------------------------------------------------------------------------------
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaafagahaiabacadae------------------aj----ajakalalakalalalakalalal--amanaoap--
> bool:0 aaafagahaiabacadae------------------al----alalalalalalalalalalalal--apaqapap--
> int:0 --afagahaiabacadae------------------al----alalalalalalalalalalalal--apaqapap--
> int:1 --afagahaiabacadae------------------aj----ajakalalakalalalakalalal--amanaoap--
> int:-1 --afagahai--------------------------ak----akajakakalakakakalakakak--anamaras--
> int:100 --afagahaiabacadae------------------at----atauajalakalalalakalalal--avawaxap--
> int:200 ----agahaiabacadae------------------ay----ayazaAajakalalalakalalal--aBaCaDap--
> int:-200 ----agahai--------------------------az----azayaEakajakakakalakakak--aCaBaFas--
> int:40000 ------ahai--acadae------------------aG----aGaHaIayazajalalakalalal--aJaKaLap--
> int:70000 ------ahai----adae------------------aM----aMaNaOaPaQajajalakalalal--aRaSaTap--
> int:3000000000 ad------ai----adae------------------aU----aUaVaWaXaYaZa0ajakalalal--a1a2a3ap--
> int:-3000000000 --------ai--------------------------aV----aVaUa4aYaXa5a6akajakakak--a2a1a7as--
> int:1099511627776 --------ai------ae------------------a8----a8a9babbbcbdbebfbgajalal--bhbibjap--
> int:9223372036854775808 ae--------------ae------------------bk----bkblbmbnbobpbqbrbsbtajal--bubvbwap--
> int:18446744073709551616 ------------------------------------bx----bxbybzbmbAbBbCbDbEbFaAaj--bGbHbIap--
> float:0000000000000000 ------------------------------------ap----apaqapapaqapapapaqapapap--apaqapap--
> float:3fe0000000000000 ------------------------------------ap----apasapapasapapapasapapap--bJasbKap--
> float:bfe0000000000000 ------------------------------------as----asapasasapasasasapasasas--asbJbLas--
> float:37a16c262777579c ------------------------------------ap----apasapapasapapapasapapap--apasbJap--
> float:7e37e43c8800759c ------------------------------------bM----bMbNbObPbQbRbSbTbUbVbWbX--bYbZb0bJ--
> none ------------------------------------------------------------------------------
# mod
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | remui i1
= ab uint8 | remui i8
= ac uint16 | remui i16
= ad uint32 | remui i32
= ae uint64 | remui i64
= af fp32 | remf f32
= ag fp64 | remf f64
= ah int8 | remsi i8
= ai int16 | remsi i16
= aj int32 | remsi i32
= ak int64 | remsi i64
= al fp16 | remf f16
= am K int:0
= an K int:1
= ao K int:-199
= ap K int:-2999999999
= aq K float:0000000000000000
= ar K float:8000000000000000
= as K float:37945d18ae49f4f0
= at K float:3ff0000000000000
= au K int:99
= av K int:199
= aw K int:-1
= ax K int:39999
= ay K int:69999
= az K int:2999999999
= aA K int:1099511627775
= aB K int:9223372036854775807
= aC K int:18446744073709551615
= aD K float:378cf66741497490
= aE K float:7e37e43c8800759c
= aF K int:100
= aG K int:-100
= aH K int:-2999999900
= aI K float:378eb8b4659ff620
= aJ K float:4059000000000000
= aK K int:200
= aL K int:-2999999800
= aM K float:379eb8b4659ff620
= aN K float:4069000000000000
= aO K int:39800
= aP K int:69800
= aQ K int:2999999800
= aR K int:-200
= aS K int:1099511627576
= aT K int:9223372036854775608
= aU K int:18446744073709551416
= aV K float:37707e5fa53ae460
= aW K int:40000
= aX K int:-2999960000
= aY K float:378730f241bfa500
= aZ K float:40e3880000000000
= a0 K int:30000
= a1 K int:70000
= a2 K int:-2999930000
= a3 K float:37944ad3f987b060
= a4 K float:40f1170000000000
= a5 K int:10000
= a6 K int:3000000000
= a7 K float:3784febfb61eece0
= a8 K float:41e65a0bc0000000
= a9 K int:60000
= ba K int:1096511627776
= bb K int:9223372033854775808
= bc K int:18446744070709551616
= bd K float:379858ec73df38c8
= be K int:76
= bf K int:176
= bg K int:-24
= bh K int:27776
= bi K int:67776
= bj K int:1511627776
= bk K int:-1488372224
= bl K int:1099511627776
= bm K float:378efb6024d32ea0
= bn K float:4270000000000000
= bo K int:8
= bp K int:-192
= bq K int:15808
= br K int:65808
= bs K int:1854775808
= bt K int:-1145224192
= bu K int:9223372036854775808
= bv K float:379e351200999690
= bw K float:43e0000000000000
= bx K int:16
= by K int:-184
= bz K int:31616
= bA K int:61616
= bB K int:709551616
= bC K int:-2290448384
= bD K float:379991d7b2447de8
= bE K float:43f0000000000000
= bF K float:3fe0000000000000
= bG K float:bfe0000000000000
= bH K float:c068f00000000000
= bI K float:c1e65a0bbff00000
= bJ K float:37845d18ae49f4f0
= bK K float:4058e00000000000
= bL K float:4068f00000000000
= bM K float:40e387f000000000
= bN K float:40f116f800000000
= bO K float:41e65a0bbff00000
= bP K float:426ffffffffff000
= bQ K float:3798a9bff7c9b4c0
= bR K float:37a16c262777579c
= bS K float:bff0000000000000
= bT K float:c069000000000000
= bU K float:c1e65a0bc0000000
= bV K float:404e000000000000
= bW K float:4064000000000000
= bX K float:c044000000000000
= bY K float:40d3b00000000000
= bZ K float:40e39c0000000000
= b0 K float:41d4dea300000000
= b1 K float:c1d7d57480000000
= b2 K float:375f2100a6525400
> int1 aa--------abacadae----afafafag------aaaa----------------ad----ae--afafafagag--
> int8 --ahaiajak------------afafafag------ahahahahahah------------------afafafagag--
> int16 --aiaiajak------------afafafag------aiaiaiaiaiaiaiai--------------afafafagag--
> int32 --ajajajak------------afafafag------ajajajajajajajajajaj----------afafafagag--
> int64 --akakakak------------afafafag------akakakakakakakakakakakakak----afafafagag--
> uint8 ab--------abacadae----afafafag------abababab--abab----------------afafafagag--
> uint16 ac--------acacadae----afafafag------acacacac--acac--ac------------afafafagag--
> uint32 ad--------adadadae----afafafag------adadadad--adad--adadad--------afafafagag--
> uint64 ae--------aeaeaeae----afafafag------aeaeaeae--aeae--aeaeae--aeae--afafafagag--
> fp8e4nv ------------------!!alafafaf!!------!!!!!!!!!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp8e5 ------------------al!!afafaf!!------!!!!!!!!!!!!!!!!!!!!!!!!!!!!--!!!!!!!!!!--
> fp16 afafafafafafafafafafafafafafag------afafafafafafafafafafafafafaf--afafafafaf--
> bf16 afafafafafafafafafafafafafafag------afafafafafafafafafafafafafaf--afafafafaf--
> fp32 afafafafafafafafafafafafafafag------afafafafafafafafafafafafafaf--afafafafaf--
> fp64 agagagagagagagagag!!!!agagagag------agagagagagagagagagagagagagag--agagagagag--
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaahaiajakabacadae!!!!afafafag------am----amamananaoanananapananan--aqarasat--
> bool:0 aaahaiajakabacadae!!!!afafafag------am----amamamamamamamamamamamam--aqaraqaq--
> int:0 --ahaiajakabacadae!!!!afafafag------am----amamamamamamamamamamamam--aqaraqaq--
> int:1 --ahaiajakabacadae!!!!afafafag------am----amamananaoanananapananan--aqarasat--
> int:-1 --ahaiajak--------!!!!afafafag------am----amamauavawaxayazawaAaBaC--aqaraDaE--
> int:100 --ahaiajakabacadae!!!!afafafag------am----amamamaFaGaFaFaFaHaFaFaF--aqaraIaJ--
> int:200 ----aiajakabacadae!!!!afafafag------am----amamamamamaKaKaKaLaKaKaK--aqaraMaN--
> int:-200 ----aiajak--------!!!!afafafag------am----amamamamamaOaPaQaRaSaTaU--aqaraVaE--
> int:40000 ------ajak--acadae!!!!afafafag------am----amamamamamamaWaWaXaWaWaW--aqaraYaZ--
> int:70000 ------ajak----adae!!!!afafafag------am----amamamamama0ama1a2a1a1a1--aqara3a4--
> int:3000000000 ad------ak----adae!!!!afafafag------am----amamamamamama5amama6a6a6--aqara7a8--
> int:-3000000000 --------ak--------!!!!afafafag------am----amamamamamama9amambabbbc--aqarbdaE--
> int:1099511627776 --------ak------ae!!!!afafafag------am----amambebfbgbhbibjbkamblbl--aqarbmbn--
> int:9223372036854775808 ae--------------ae!!!!afafafag------am----amambobobpbqbrbsbtamambu--aqarbvbw--
> int:18446744073709551616 ------------------------------------am----amambxbxbybzbAbBbCamamam--aqarbDbE--
> float:0000000000000000 afafafafafafafafaf!!!!afafafag------aq----aqaraqaqaraqaqaqaraqaqaq--aqaraqaq--
> float:3fe0000000000000 afafafafafafafafaf!!!!afafafag------bF----bFbGbFbFbHbFbFbFbIbFbFbF--aqarbJbF--
> float:bfe0000000000000 afafafafafafafafaf!!!!afafafag------bF----bFbGbKbLbGbMbNbObGbPbwbE--aqarbQaE--
> float:37a16c262777579c agagagagagagagagag!!!!afafafag------bR----bRbSbRbRbTbRbRbRbUbRbRbR--bRbGaqbR--
> float:7e37e43c8800759c agagagagagagagagag!!!!afafafag------aq----aqarbVbWbXbYbZb0b1aqaqaq--aqarb2aq--
> none ------------------------------------------------------------------------------
# and
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | andi i1
= b int8 | andi i8
= c int16 | andi i16
= d int32 | andi i32
= e int64 | andi i64
= f uint8 | andi i8
= g uint16 | andi i16
= h uint32 | andi i32
= i uint64 | andi i64
= j K bool:1
= k K bool:0
= l K int:0
= m K int:1
= n K int:-1
= o K int:100
= p K int:200
= q K int:-200
= r K int:40000
= s K int:70000
= t K int:3000000000
= u K int:-3000000000
= v K int:1099511627776
= w K int:9223372036854775808
= x K int:18446744073709551616
= y K int:64
= z K int:32
= A K int:96
= B K int:8
= C K int:39936
= D K int:69936
= E K int:4160
= F K int:7168
= G K int:32768
= H K int:4096
= I K int:65536
= J K int:512
> int1 abcdefghi---------aaddddddddheei-------
> int8 bbcdefghi---------bbbbbb---------------
> int16 cccdecghi---------cccccccc-------------
> int32 ddddeddhi---------dddddddddd-----------
> int64 eeeeeeeei---------eeeeeeeeeeeee--------
> uint8 ffcdefghi---------ffff-ff--------------
> uint16 gggdegghi---------gggg-gg-g------------
> uint32 hhhhehhhi---------hhhh-hh-hhh----------
> uint64 iiiiiiiii---------iiii-ii-iii-ii-------
> fp8e4nv ---------------------------------------
> fp8e5 ---------------------------------------
> fp16 ---------------------------------------
> bf16 ---------------------------------------
> fp32 ---------------------------------------
> fp64 ---------------------------------------
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi---------jklmmllllllllll------
> bool:0 abcdefghi---------kklllllllllllll------
> int:0 dbcdefghi---------lllllllllllllll------
> int:1 dbcdefghi---------mllmmllllllllll------
> int:-1 dbcde-------------mllmnopqrstuvwx------
> int:100 dbcdefghi---------llllooyzyAlllll------
> int:200 d-cdefghi---------llllpypByylllll------
> int:-200 d-cde-------------llllqzBqCDtuvwx------
> int:40000 d--de-ghi---------llllryyCrEFGlll------
> int:70000 d--de--hi---------llllsAyDEsHIlll------
> int:3000000000 h---e--hi---------lllltlltFHtJlll------
> int:-3000000000 e---e-------------llllulluGIJuvwx------
> int:1099511627776 e---e---i---------llllvllvlllvvll------
> int:9223372036854775808 i-------i---------llllwllwlllwlwl------
> int:18446744073709551616 ------------------llllxllxlllxllx------
> float:0000000000000000 ---------------------------------------
> float:3fe0000000000000 ---------------------------------------
> float:bfe0000000000000 ---------------------------------------
> float:37a16c262777579c ---------------------------------------
> float:7e37e43c8800759c ---------------------------------------
> none ---------------------------------------
# or
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | ori i1
= ab int8 | ori i8
= ac int16 | ori i16
= ad int32 | ori i32
= ae int64 | ori i64
= af uint8 | ori i8
= ag uint16 | ori i16
= ah uint32 | ori i32
= ai uint64 | ori i64
= aj K bool:1
= ak K int:1
= al K int:-1
= am K int:101
= an K int:201
= ao K int:-199
= ap K int:40001
= aq K int:70001
= ar K int:3000000001
= as K int:-2999999999
= at K int:1099511627777
= au K int:9223372036854775809
= av K int:18446744073709551617
= aw K bool:0
= ax K int:0
= ay K int:100
= az K int:200
= aA K int:-200
= aB K int:40000
= aC K int:70000
= aD K int:3000000000
= aE K int:-3000000000
= aF K int:1099511627776
= aG K int:9223372036854775808
= aH K int:18446744073709551616
= aI K int:236
= aJ K int:-132
= aK K int:40036
= aL K int:70004
= aM K int:3000000100
= aN K int:-2999999900
= aO K int:1099511627876
= aP K int:9223372036854775908
= aQ K int:18446744073709551716
= aR K int:-8
= aS K int:40136
= aT K int:70136
= aU K int:3000000200
= aV K int:-2999999800
= aW K int:1099511627976
= aX K int:9223372036854776008
= aY K int:18446744073709551816
= aZ K int:-136
= a0 K int:105840
= a1 K int:3000032832
= a2 K int:-2999992768
= a3 K int:1099511667776
= a4 K int:9223372036854815808
= a5 K int:18446744073709591616
= a6 K int:3000065904
= a7 K int:-2999995536
= a8 K int:1099511697776
= a9 K int:9223372036854845808
= ba K int:18446744073709621616
= bb K int:-512
= bc K int:1102511627776
= bd K int:9223372039854775808
= be K int:18446744076709551616
= bf K int:9223373136366403584
= bg K int:18446745173221179392
= bh K int:27670116110564327424
> int1 aaabacadaeafagahai------------------aaaaadadadadadadadadahaeaeai--------------
> int8 ababacadaeafagahai------------------abababababab------------------------------
> int16 acacacadaeacagahai------------------acacacacacacacac--------------------------
> int32 adadadadaeadadahai------------------adadadadadadadadadad----------------------
> int64 aeaeaeaeaeaeaeaeai------------------aeaeaeaeaeaeaeaeaeaeaeaeae----------------
> uint8 afafacadaeafagahai------------------afafafaf--afaf----------------------------
> uint16 agagagadaeagagahai------------------agagagag--agag--ag------------------------
> uint32 ahahahahaeahahahai------------------ahahahah--ahah--ahahah--------------------
> uint64 aiaiaiaiaiaiaiaiai------------------aiaiaiai--aiai--aiaiai--aiai--------------
> fp8e4nv ------------------------------------------------------------------------------
> fp8e5 ------------------------------------------------------------------------------
> fp16 ------------------------------------------------------------------------------
> bf16 ------------------------------------------------------------------------------
> fp32 ------------------------------------------------------------------------------
> fp64 ------------------------------------------------------------------------------
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaabacadaeafagahai------------------ajajakakalamanaoapaqarasatauav------------
> bool:0 aaabacadaeafagahai------------------ajawaxakalayazaAaBaCaDaEaFaGaH------------
> int:0 adabacadaeafagahai------------------akaxaxakalayazaAaBaCaDaEaFaGaH------------
> int:1 adabacadaeafagahai------------------akakakakalamanaoapaqarasatauav------------
> int:-1 adabacadae--------------------------alalalalalalalalalalalalalalal------------
> int:100 adabacadaeafagahai------------------amayayamalayaIaJaKaLaMaNaOaPaQ------------
> int:200 ad--acadaeafagahai------------------anazazanalaIazaRaSaTaUaVaWaXaY------------
> int:-200 ad--acadae--------------------------aoaAaAaoalaJaRaAaZaZaAaAaAaAaA------------
> int:40000 ad----adae--agahai------------------apaBaBapalaKaSaZaBa0a1a2a3a4a5------------
> int:70000 ad----adae----ahai------------------aqaCaCaqalaLaTaZa0aCa6a7a8a9ba------------
> int:3000000000 ah------ae----ahai------------------araDaDaralaMaUaAa1a6aDbbbcbdbe------------
> int:-3000000000 ae------ae--------------------------asaEaEasalaNaVaAa2a7bbaEaEaEaE------------
> int:1099511627776 ae------ae------ai------------------ataFaFatalaOaWaAa3a8bcaEaFbfbg------------
> int:9223372036854775808 ai--------------ai------------------auaGaGaualaPaXaAa4a9bdaEbfaGbh------------
> int:18446744073709551616 ------------------------------------avaHaHavalaQaYaAa5babeaEbgbhaH------------
> float:0000000000000000 ------------------------------------------------------------------------------
> float:3fe0000000000000 ------------------------------------------------------------------------------
> float:bfe0000000000000 ------------------------------------------------------------------------------
> float:37a16c262777579c ------------------------------------------------------------------------------
> float:7e37e43c8800759c ------------------------------------------------------------------------------
> none ------------------------------------------------------------------------------
# xor
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | xori i1
= ab int8 | xori i8
= ac int16 | xori i16
= ad int32 | xori i32
= ae int64 | xori i64
= af uint8 | xori i8
= ag uint16 | xori i16
= ah uint32 | xori i32
= ai uint64 | xori i64
= aj K bool:0
= ak K bool:1
= al K int:1
= am K int:0
= an K int:-2
= ao K int:101
= ap K int:201
= aq K int:-199
= ar K int:40001
= as K int:70001
= at K int:3000000001
= au K int:-2999999999
= av K int:1099511627777
= aw K int:9223372036854775809
= ax K int:18446744073709551617
= ay K int:-1
= az K int:100
= aA K int:200
= aB K int:-200
= aC K int:40000
= aD K int:70000
= aE K int:3000000000
= aF K int:-3000000000
= aG K int:1099511627776
= aH K int:9223372036854775808
= aI K int:18446744073709551616
= aJ K int:-101
= aK K int:-201
= aL K int:199
= aM K int:-40001
= aN K int:-70001
= aO K int:-3000000001
= aP K int:2999999999
= aQ K int:-1099511627777
= aR K int:-9223372036854775809
= aS K int:-18446744073709551617
= aT K int:172
= aU K int:-164
= aV K int:39972
= aW K int:69908
= aX K int:3000000100
= aY K int:-2999999900
= aZ K int:1099511627876
= a0 K int:9223372036854775908
= a1 K int:18446744073709551716
= a2 K int:-16
= a3 K int:40072
= a4 K int:70072
= a5 K int:3000000200
= a6 K int:-2999999800
= a7 K int:1099511627976
= a8 K int:9223372036854776008
= a9 K int:18446744073709551816
= ba K int:-40072
= bb K int:-70072
= bc K int:-3000000200
= bd K int:2999999800
= be K int:-1099511627976
= bf K int:-9223372036854776008
= bg K int:-18446744073709551816
= bh K int:101680
= bi K int:3000025664
= bj K int:-3000025536
= bk K int:1099511667776
= bl K int:9223372036854815808
= bm K int:18446744073709591616
= bn K int:3000061808
= bo K int:-3000061072
= bp K int:1099511697776
= bq K int:9223372036854845808
= br K int:18446744073709621616
= bs K int:-1024
= bt K int:1102511627776
= bu K int:9223372039854775808
= bv K int:18446744076709551616
= bw K int:-1102511627776
= bx K int:-9223372039854775808
= by K int:-18446744076709551616
= bz K int:9223373136366403584
= bA K int:18446745173221179392
= bB K int:27670116110564327424
> int1 aaabacadaeafagahai------------------aaaaadadadadadadadadahaeaeai--------------
> int8 ababacadaeafagahai------------------abababababab------------------------------
> int16 acacacadaeacagahai------------------acacacacacacacac--------------------------
> int32 adadadadaeadadahai------------------adadadadadadadadadad----------------------
> int64 aeaeaeaeaeaeaeaeai------------------aeaeaeaeaeaeaeaeaeaeaeaeae----------------
> uint8 afafacadaeafagahai------------------afafafaf--afaf----------------------------
> uint16 agagagadaeagagahai------------------agagagag--agag--ag------------------------
> uint32 ahahahahaeahahahai------------------ahahahah--ahah--ahahah--------------------
> uint64 aiaiaiaiaiaiaiaiai------------------aiaiaiai--aiai--aiaiai--aiai--------------
> fp8e4nv ------------------------------------------------------------------------------
> fp8e5 ------------------------------------------------------------------------------
> fp16 ------------------------------------------------------------------------------
> bf16 ------------------------------------------------------------------------------
> fp32 ------------------------------------------------------------------------------
> fp64 ------------------------------------------------------------------------------
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaabacadaeafagahai------------------ajakalamanaoapaqarasatauavawax------------
> bool:0 aaabacadaeafagahai------------------akajamalayazaAaBaCaDaEaFaGaHaI------------
> int:0 adabacadaeafagahai------------------alamamalayazaAaBaCaDaEaFaGaHaI------------
> int:1 adabacadaeafagahai------------------amalalamanaoapaqarasatauavawax------------
> int:-1 adabacadae--------------------------anayayanamaJaKaLaMaNaOaPaQaRaS------------
> int:100 adabacadaeafagahai------------------aoazazaoaJamaTaUaVaWaXaYaZa0a1------------
> int:200 ad--acadaeafagahai------------------apaAaAapaKaTama2a3a4a5a6a7a8a9------------
> int:-200 ad--acadae--------------------------aqaBaBaqaLaUa2ambabbbcbdbebfbg------------
> int:40000 ad----adae--agahai------------------araCaCaraMaVa3baambhbibjbkblbm------------
> int:70000 ad----adae----ahai------------------asaDaDasaNaWa4bbbhambnbobpbqbr------------
> int:3000000000 ah------ae----ahai------------------ataEaEataOaXa5bcbibnambsbtbubv------------
> int:-3000000000 ae------ae--------------------------auaFaFauaPaYa6bdbjbobsambwbxby------------
> int:1099511627776 ae------ae------ai------------------avaGaGavaQaZa7bebkbpbtbwambzbA------------
> int:9223372036854775808 ai--------------ai------------------awaHaHawaRa0a8bfblbqbubxbzambB------------
> int:18446744073709551616 ------------------------------------axaIaIaxaSa1a9bgbmbrbvbybAbBam------------
> float:0000000000000000 ------------------------------------------------------------------------------
> float:3fe0000000000000 ------------------------------------------------------------------------------
> float:bfe0000000000000 ------------------------------------------------------------------------------
> float:37a16c262777579c ------------------------------------------------------------------------------
> float:7e37e43c8800759c ------------------------------------------------------------------------------
> none ------------------------------------------------------------------------------
# shl
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | shli i1
= ab int8 | shli i8
= ac int16 | shli i16
= ad int32 | shli i32
= ae int64 | shli i64
= af uint8 | shli i8
= ag uint16 | shli i16
= ah uint32 | shli i32
= ai uint64 | shli i64
= aj K int:2
= ak K int:1
= al K int:1267650600228229401496703205376
= am K int:1606938044258990275541962092341162602522202993782792835301376
= an K long:40001:0
= ao K long:70001:0
= ap K int:0
= aq K int:-2
= ar K int:-1
= as K int:-1267650600228229401496703205376
= at K int:-1606938044258990275541962092341162602522202993782792835301376
= au K long:-40001:0
= av K long:-70001:0
= aw K int:200
= ax K int:100
= ay K int:126765060022822940149670320537600
= az K int:160693804425899027554196209234116260252220299378279283530137600
= aA K long:40007:0
= aB K long:70007:0
= aC K int:400
= aD K int:253530120045645880299340641075200
= aE K int:321387608851798055108392418468232520504440598756558567060275200
= aF K long:40008:0
= aG K long:70008:0
= aH K int:-400
= aI K int:-200
= aJ K int:-253530120045645880299340641075200
= aK K int:-321387608851798055108392418468232520504440598756558567060275200
= aL K long:-40008:0
= aM K long:-70008:0
= aN K int:80000
= aO K int:40000
= aP K int:50706024009129176059868128215040000
= aQ K int:64277521770359611021678483693646504100888119751311713412055040000
= aR K long:40016:0
= aS K long:70016:0
= aT K int:140000
= aU K int:70000
= aV K int:88735542015976058104769224376320000
= aW K int:112485663098129319287937346463881382176554209564795498471096320000
= aX K long:40017:0
= aY K long:70017:0
= aZ K int:6000000000
= a0 K int:3000000000
= a1 K int:3802951800684688204490109616128000000000
= a2 K int:4820814132776970826625886277023487807566608981348378505904128000000000
= a3 K long:40032:0
= a4 K long:70032:0
= a5 K int:-6000000000
= a6 K int:-3000000000
= a7 K int:-3802951800684688204490109616128000000000
= a8 K int:-4820814132776970826625886277023487807566608981348378505904128000000000
= a9 K long:-40032:0
= ba K long:-70032:0
= bb K int:2199023255552
= bc K int:1099511627776
= bd K int:1393796574908163946345982392040522594123776
= be K int:1766847064778384329583297500742918515827483896875618958121606201292619776
= bf K long:40041:0
= bg K long:70041:0
= bh K int:18446744073709551616
= bi K int:9223372036854775808
= bj K int:11692013098647223345629478661730264157247460343808
= bk K long:264:0
= bl K long:40064:0
= bm K long:70064:0
= bn K int:36893488147419103232
= bo K int:23384026197294446691258957323460528314494920687616
= bp K long:265:0
= bq K long:40065:0
= br K long:70065:0
> int1 aaabacadaeafagahai------------------aaaaadadadadadadadadahaeaeai--------------
> int8 ababacadaeafagahai------------------abababababab------------------------------
> int16 acacacadaeacagahai------------------acacacacacacacac--------------------------
> int32 adadadadaeadadahai------------------adadadadadadadadadad----------------------
> int64 aeaeaeaeaeaeaeaeai------------------aeaeaeaeaeaeaeaeaeaeaeaeae----------------
> uint8 afafacadaeafagahai------------------afafafaf--afaf----------------------------
> uint16 agagagadaeagagahai------------------agagagag--agag--ag------------------------
> uint32 ahahahahaeahahahai------------------ahahahah--ahah--ahahah--------------------
> uint64 aiaiaiaiaiaiaiaiai------------------aiaiaiai--aiai--aiaiai--aiai--------------
> fp8e4nv ------------------------------------------------------------------------------
> fp8e5 ------------------------------------------------------------------------------
> fp16 ------------------------------------------------------------------------------
> bf16 ------------------------------------------------------------------------------
> fp32 ------------------------------------------------------------------------------
> fp64 ------------------------------------------------------------------------------
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaabacadaeafagahai------------------ajakakaj--alam--anao~~--~~----------------
> bool:0 aaabacadaeafagahai------------------apapapap--apap--apapap--apapap------------
> int:0 adabacadaeafagahai------------------apapapap--apap--apapap--apapap------------
> int:1 adabacadaeafagahai------------------ajakakaj--alam--anao~~--~~----------------
> int:-1 adabacadae--------------------------aqararaq--asat--auav~~--~~----------------
> int:100 adabacadaeafagahai------------------awaxaxaw--ayaz--aAaB~~--~~----------------
> int:200 ad--acadaeafagahai------------------aCawawaC--aDaE--aFaG~~--~~----------------
> int:-200 ad--acadae--------------------------aHaIaIaH--aJaK--aLaM~~--~~----------------
> int:40000 ad----adae--agahai------------------aNaOaOaN--aPaQ--aRaS~~--~~----------------
> int:70000 ad----adae----ahai------------------aTaUaUaT--aVaW--aXaY~~--~~----------------
> int:3000000000 ah------ae----ahai------------------aZa0a0aZ--a1a2--a3a4~~--~~----------------
> int:-3000000000 ae------ae--------------------------a5a6a6a5--a7a8--a9ba~~--~~----------------
> int:1099511627776 ae------ae------ai------------------bbbcbcbb--bdbe--bfbg~~--~~----------------
> int:9223372036854775808 ai--------------ai------------------bhbibibh--bjbk--blbm~~--~~----------------
> int:18446744073709551616 ------------------------------------bnbhbhbn--bobp--bqbr~~--~~----------------
> float:0000000000000000 ------------------------------------------------------------------------------
> float:3fe0000000000000 ------------------------------------------------------------------------------
> float:bfe0000000000000 ------------------------------------------------------------------------------
> float:37a16c262777579c ------------------------------------------------------------------------------
> float:7e37e43c8800759c ------------------------------------------------------------------------------
> none ------------------------------------------------------------------------------
# shr
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | shrui i1
= b int8 | shrui i8
= c int16 | shrui i16
= d int32 | shrui i32
= e int64 | shrui i64
= f uint8 | shrui i8
= g uint16 | shrui i16
= h uint32 | shrui i32
= i uint64 | shrui i64
= j int8 | shrsi i8
= k int16 | shrsi i16
= l int32 | shrsi i32
= m int64 | shrsi i64
= n uint8 | shrsi i8
= o uint16 | shrsi i16
= p uint32 | shrsi i32
= q uint64 | shrsi i64
= r K int:0
= s K int:1
= t K int:-1
= u K int:50
= v K int:100
= w K int:200
= x K int:-100
= y K int:-200
= z K int:20000
= A K int:40000
= B K int:35000
= C K int:70000
= D K int:1500000000
= E K int:3000000000
= F K int:-1500000000
= G K int:-3000000000
= H K int:549755813888
= I K int:1099511627776
= J K int:4611686018427387904
= K K int:9223372036854775808
= L K int:18446744073709551616
> int1 abcdefghi---------aaddddddddheei-------
> int8 jjklmnopq---------jjjjjj---------------
> int16 kkklmkopq---------kkkkkkkk-------------
> int32 llllmllpq---------llllllllll-----------
> int64 mmmmmmmmq---------mmmmmmmmmmmmm--------
> uint8 ffcdefghi---------ffff-ff--------------
> uint16 gggdegghi---------gggg-gg-g------------
> uint32 hhhhehhhi---------hhhh-hh-hhh----------
> uint64 iiiiiiiii---------iiii-ii-iii-ii-------
> fp8e4nv ---------------------------------------
> fp8e5 ---------------------------------------
> fp16 ---------------------------------------
> bf16 ---------------------------------------
> fp32 ---------------------------------------
> fp64 ---------------------------------------
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 ajklmfghi---------rssr-rr-rrr-rrr------
> bool:0 ajklmfghi---------rrrr-rr-rrr-rrr------
> int:0 djklmfghi---------rrrr-rr-rrr-rrr------
> int:1 djklmfghi---------rssr-rr-rrr-rrr------
> int:-1 djklm-------------tttt-tt-ttt-ttt------
> int:100 djklmfghi---------uvvu-rr-rrr-rrr------
> int:200 d-klmfghi---------vwwv-rr-rrr-rrr------
> int:-200 d-klm-------------xyyx-tt-ttt-ttt------
> int:40000 d--lm-ghi---------zAAz-rr-rrr-rrr------
> int:70000 d--lm--hi---------BCCB-rr-rrr-rrr------
> int:3000000000 h---m--hi---------DEED-rr-rrr-rrr------
> int:-3000000000 e---m-------------FGGF-tt-ttt-ttt------
> int:1099511627776 e---m---i---------HIIH-rr-rrr-rrr------
> int:9223372036854775808 i-------i---------JKKJ-rr-rrr-rrr------
> int:18446744073709551616 ------------------KLLK-rr-rrr-rrr------
> float:0000000000000000 ---------------------------------------
> float:3fe0000000000000 ---------------------------------------
> float:bfe0000000000000 ---------------------------------------
> float:37a16c262777579c ---------------------------------------
> float:7e37e43c8800759c ---------------------------------------
> none ---------------------------------------
# lt
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | cmpi.ult i1
= ab int1 | extui i1 i8;cmpi.slt i8
= ac int1 | extui i1 i16;cmpi.slt i16
= ad int1 | extui i1 i32;cmpi.slt i32
= ae int1 | extui i1 i64;cmpi.slt i64
= af int1 | extui i1 i8;cmpi.ult i8
= ag int1 | extui i1 i16;cmpi.ult i16
= ah int1 | extui i1 i32;cmpi.ult i32
= ai int1 | extui i1 i64;cmpi.ult i64
= aj int1 | uitofp i1 f16;cmpf.olt f16
= ak int1 | uitofp i1 f32;extf bf16 f32;cmpf.olt f32
= al int1 | uitofp i1 f32;cmpf.olt f32
= am int1 | uitofp i1 f64;cmpf.olt f64
= an int1 | cmpi.slt i8
= ao int1 | extsi i8 i16;cmpi.slt i16
= ap int1 | extsi i8 i32;cmpi.slt i32
= aq int1 | extsi i8 i64;cmpi.slt i64
= ar int1 | cmpi.ult i8
= as int1 | extsi i8 i16;cmpi.ult i16
= at int1 | extsi i8 i32;cmpi.ult i32
= au int1 | extsi i8 i64;cmpi.ult i64
= av int1 | sitofp i8 f16;cmpf.olt f16
= aw int1 | sitofp i8 f32;extf bf16 f32;cmpf.olt f32
= ax int1 | sitofp i8 f32;cmpf.olt f32
= ay int1 | sitofp i8 f64;cmpf.olt f64
= az int1 | cmpi.slt i16
= aA int1 | extsi i16 i32;cmpi.slt i32
= aB int1 | extsi i16 i64;cmpi.slt i64
= aC int1 | extui i8 i16;cmpi.slt i16
= aD int1 | cmpi.ult i16
= aE int1 | extsi i16 i32;cmpi.ult i32
= aF int1 | extsi i16 i64;cmpi.ult i64
= aG int1 | sitofp i16 f16;cmpf.olt f16
= aH int1 | sitofp i16 f32;extf bf16 f32;cmpf.olt f32
= aI int1 | sitofp i16 f32;cmpf.olt f32
= aJ int1 | sitofp i16 f64;cmpf.olt f64
= aK int1 | cmpi.slt i32
= aL int1 | extsi i32 i64;cmpi.slt i64
= aM int1 | extui i8 i32;cmpi.slt i32
= aN int1 | extui i16 i32;cmpi.slt i32
= aO int1 | cmpi.ult i32
= aP int1 | extsi i32 i64;cmpi.ult i64
= aQ int1 | sitofp i32 f16;cmpf.olt f16
= aR int1 | sitofp i32 f32;extf bf16 f32;cmpf.olt f32
= aS int1 | sitofp i32 f32;cmpf.olt f32
= aT int1 | sitofp i32 f64;cmpf.olt f64
= aU int1 | cmpi.slt i64
= aV int1 | extui i8 i64;cmpi.slt i64
= aW int1 | extui i16 i64;cmpi.slt i64
= aX int1 | extui i32 i64;cmpi.slt i64
= aY int1 | cmpi.ult i64
= aZ int1 | sitofp i64 f16;cmpf.olt f16
= a0 int1 | sitofp i64 f32;extf bf16 f32;cmpf.olt f32
= a1 int1 | sitofp i64 f32;cmpf.olt f32
= a2 int1 | sitofp i64 f64;cmpf.olt f64
= a3 int1 | extui i8 i16;cmpi.ult i16
= a4 int1 | extui i8 i32;cmpi.ult i32
= a5 int1 | extui i8 i64;cmpi.ult i64
= a6 int1 | uitofp i8 f16;cmpf.olt f16
= a7 int1 | uitofp i8 f32;extf bf16 f32;cmpf.olt f32
= a8 int1 | uitofp i8 f32;cmpf.olt f32
= a9 int1 | uitofp i8 f64;cmpf.olt f64
= ba int1 | extui i16 i32;cmpi.ult i32
= bb int1 | extui i16 i64;cmpi.ult i64
= bc int1 | uitofp i16 f16;cmpf.olt f16
= bd int1 | uitofp i16 f32;extf bf16 f32;cmpf.olt f32
= be int1 | uitofp i16 f32;cmpf.olt f32
= bf int1 | uitofp i16 f64;cmpf.olt f64
= bg int1 | extui i32 i64;cmpi.ult i64
= bh int1 | uitofp i32 f16;cmpf.olt f16
= bi int1 | uitofp i32 f32;extf bf16 f32;cmpf.olt f32
= bj int1 | uitofp i32 f32;cmpf.olt f32
= bk int1 | uitofp i32 f64;cmpf.olt f64
= bl int1 | uitofp i64 f16;cmpf.olt f16
= bm int1 | uitofp i64 f32;extf bf16 f32;cmpf.olt f32
= bn int1 | uitofp i64 f32;cmpf.olt f32
= bo int1 | uitofp i64 f64;cmpf.olt f64
= bp int1 | fp_to_fp f8E4M3FN f16;fp_to_fp f8E5M2 f16;cmpf.olt f16
= bq int1 | fp_to_fp f8E4M3FN f16;cmpf.olt f16
= br int1 | fp_to_fp f8E4M3FN f32;extf bf16 f32;cmpf.olt f32
= bs int1 | fp_to_fp f8E4M3FN f32;cmpf.olt f32
= bt int1 | fp_to_fp f8E5M2 f16;fp_to_fp f8E4M3FN f16;cmpf.olt f16
= bu int1 | fp_to_fp f8E5M2 f16;cmpf.olt f16
= bv int1 | fp_to_fp f8E5M2 f32;extf bf16 f32;cmpf.olt f32
= bw int1 | fp_to_fp f8E5M2 f32;cmpf.olt f32
= bx int1 | cmpf.olt f16
= by int1 | extf bf16 f32;truncf f32 f16;cmpf.olt f16
= bz int1 | extf f16 f32;cmpf.olt f32
= bA int1 | extf f16 f32;extf f32 f64;cmpf.olt f64
= bB int1 | extf bf16 f32;uitofp i1 f32;cmpf.olt f32
= bC int1 | extf bf16 f32;sitofp i8 f32;cmpf.olt f32
= bD int1 | extf bf16 f32;sitofp i16 f32;cmpf.olt f32
= bE int1 | extf bf16 f32;sitofp i32 f32;cmpf.olt f32
= bF int1 | extf bf16 f32;sitofp i64 f32;cmpf.olt f32
= bG int1 | extf bf16 f32;uitofp i8 f32;cmpf.olt f32
= bH int1 | extf bf16 f32;uitofp i16 f32;cmpf.olt f32
= bI int1 | extf bf16 f32;uitofp i32 f32;cmpf.olt f32
= bJ int1 | extf bf16 f32;uitofp i64 f32;cmpf.olt f32
= bK int1 | extf bf16 f32;fp_to_fp f8E4M3FN f32;cmpf.olt f32
= bL int1 | extf bf16 f32;fp_to_fp f8E5M2 f32;cmpf.olt f32
= bM int1 | cmpf.olt bf16
= bN int1 | extf bf16 f32;cmpf.olt f32
= bO int1 | extf bf16 f32;extf f32 f64;cmpf.olt f64
= bP int1 | cmpf.olt f32
= bQ int1 | extf f32 f64;cmpf.olt f64
= bR int1 | cmpf.olt f64
= bS K bool:0
= bT K bool:1
> int1 aaabacadaeafagahai----ajakalam------aaaaadadadadadadadadahaeaeai--alalalamam--
> int8 abanaoapaqarasatau----avawaxay------ababapapapapapapapapataqaqau--axaxaxayay--
> int16 acaoazaAaBaCaDaEaF----aGaHaIaJ------acacaAaAaAaAaAaAaAaAaEaBaBaF--aIaIaIaJaJ--
> int32 adapaAaKaLaMaNaOaP----aQaRaSaT------adadaKaKaKaKaKaKaKaKaOaLaLaP--aSaSaSaTaT--
> int64 aeaqaBaLaUaVaWaXaY----aZa0a1a2------aeaeaLaLaLaLaLaLaLaLaXaUaUaY--a1a1a1a2a2--
> uint8 afaraCaMaVara3a4a5----a6a7a8a9------afafaMaMaMaMaMaMaMaMa4aVaVa5--a8a8a8a9a9--
> uint16 agasaDaNaWa3aDbabb----bcbdbebf------agagaNaNaNaNaNaNaNaNbaaWaWbb--bebebebfbf--
> uint32 ahataEaOaXa4baaObg----bhbibjbk------ahahaOaOaOaOaOaOaOaOaOaXaXbg--bjbjbjbkbk--
> uint64 aiauaFaPaYa5bbbgaY----blbmbnbo------aiaiaPaPaPaPaPaPaPaPbgaYaYaY--bnbnbnbobo--
> fp8e4nv ------------------!!bpbqbrbs!!------------------------------------bsbsbs!!!!--
> fp8e5 ------------------bt!!bubvbw!!------------------------------------bwbwbw!!!!--
> fp16 ajavaGaQaZa6bcbhblbqbubxbybzbA------ajajaQaQaQaQaQaQaQaQbhaZaZbl--bzbzbzbAbA--
> bf16 bBbCbDbEbFbGbHbIbJbKbLbybMbNbO------bBbBbEbEbEbEbEbEbEbEbIbFbFbJ--bNbNbNbObO--
> fp32 alaxaIaSa1a8bebjbnbsbwbzbNbPbQ------alalaSaSaSaSaSaSaSaSbja1a1bn--bPbPbPbQbQ--
> fp64 amayaJaTa2a9bfbkbo!!!!bAbObQbR------amamaTaTaTaTaTaTaTaTbka2a2bo--bQbQbQbRbR--
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 aaabacadaeafagahai----ajakalam------bSbSbSbSbSbTbTbSbTbTbTbSbTbTbTbSbSbSbSbT--
> bool:0 aaabacadaeafagahai----ajakalam------bTbSbSbTbSbTbTbSbTbTbTbSbTbTbTbSbTbSbTbT--
> int:0 adapaAaKaLaMaNaOaP----aQaRaSaT------bTbSbSbTbSbTbTbSbTbTbTbSbTbTbTbSbTbSbTbT--
> int:1 adapaAaKaLaMaNaOaP----aQaRaSaT------bSbSbSbSbSbTbTbSbTbTbTbSbTbTbTbSbSbSbSbT--
> int:-1 adapaAaKaLaMaNaOaP----aQaRaSaT------bTbTbTbTbSbTbTbSbTbTbTbSbTbTbTbTbTbTbTbT--
> int:100 adapaAaKaLaMaNaOaP----aQaRaSaT------bSbSbSbSbSbSbTbSbTbTbTbSbTbTbTbSbSbSbSbT--
> int:200 adapaAaKaLaMaNaOaP----aQaRaSaT------bSbSbSbSbSbSbSbSbTbTbTbSbTbTbTbSbSbSbSbT--
> int:-200 adapaAaKaLaMaNaOaP----aQaRaSaT------bTbTbTbTbTbTbTbSbTbTbTbSbTbTbTbTbTbTbTbT--
> int:40000 adapaAaKaLaMaNaOaP----aQaRaSaT------bSbSbSbSbSbSbSbSbSbTbTbSbTbTbTbSbSbSbSbT--
> int:70000 adapaAaKaLaMaNaOaP----aQaRaSaT------bSbSbSbSbSbSbSbSbSbSbTbSbTbTbTbSbSbSbSbT--
> int:3000000000 ahataEaOaXa4baaObg----bhbibjbk------bSbSbSbSbSbSbSbSbSbSbSbSbTbTbTbSbSbSbSbT--
> int:-3000000000 aeaqaBaLaUaVaWaXaY----aZa0a1a2------bTbTbTbTbTbTbTbTbTbTbTbSbTbTbTbTbTbTbTbT--
> int:1099511627776 aeaqaBaLaUaVaWaXaY----aZa0a1a2------bSbSbSbSbSbSbSbSbSbSbSbSbSbTbTbSbSbSbSbT--
> int:9223372036854775808 aiauaFaPaYa5bbbgaY----blbmbnbo------bSbSbSbSbSbSbSbSbSbSbSbSbSbSbTbSbSbSbSbT--
> int:18446744073709551616 ------------------------------------bSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbT--
> float:0000000000000000 alaxaIaSa1a8bebjbnbsbwbzbNbPbQ------bTbSbSbTbSbTbTbSbTbTbTbSbTbTbTbSbTbSbTbT--
> float:3fe0000000000000 alaxaIaSa1a8bebjbnbsbwbzbNbPbQ------bTbSbSbTbSbTbTbSbTbTbTbSbTbTbTbSbSbSbSbT--
> float:bfe0000000000000 alaxaIaSa1a8bebjbnbsbwbzbNbPbQ------bTbTbTbTbSbTbTbSbTbTbTbSbTbTbTbTbTbSbTbT--
> float:37a16c262777579c amayaJaTa2a9bfbkbo!!!!bAbObQbR------bTbSbSbTbSbTbTbSbTbTbTbSbTbTbTbSbTbSbSbT--
> float:7e37e43c8800759c amayaJaTa2a9bfbkbo!!!!bAbObQbR------bSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbSbS--
> none ------------------------------------------------------------------------------
# le
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | cmpi.ule i1
= b int1 | cmpi.sle i8
= c int1 | cmpi.sle i16
= d int1 | cmpi.sle i32
= e int1 | cmpi.sle i64
= f int1 | cmpi.ule i8
= g int1 | cmpi.ule i16
= h int1 | cmpi.ule i32
= i int1 | cmpi.ule i64
= j int1 | cmpf.ole f16
= k int1 | cmpf.ole f32
= l int1 | cmpf.ole f64
= m int1 | cmpf.ole bf16
= n K bool:1
= o K bool:0
> int1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int8 bbcdefghi--jkkl---bbddddddddheei-kkkll-
> int16 cccdecghi--jkkl---ccddddddddheei-kkkll-
> int32 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int64 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> uint8 ffcdefghi--jkkl---ffddddddddheei-kkkll-
> uint16 gggdegghi--jkkl---ggddddddddheei-kkkll-
> uint32 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> uint64 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> fp8e4nv ---------!jjkk!------------------kkk!!-
> fp8e5 ---------j!jkk!------------------kkk!!-
> fp16 jjjjjjjjjjjjjkl---jjjjjjjjjjjjjj-kkkll-
> bf16 kkkkkkkkkkkjmkl---kkkkkkkkkkkkkk-kkkll-
> fp32 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp64 lllllllll!!llll---llllllllllllll-lllll-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi--jkkl---noononnonnnonnnoooon-
> bool:0 abcdefghi--jkkl---nnnnonnonnnonnnnnonn-
> int:0 ddddeddhi--jkkl---nnnnonnonnnonnnnnonn-
> int:1 ddddeddhi--jkkl---noononnonnnonnnoooon-
> int:-1 ddddeddhi--jkkl---nnnnnnnonnnonnnnnnnn-
> int:100 ddddeddhi--jkkl---ooooonnonnnonnnoooon-
> int:200 ddddeddhi--jkkl---oooooononnnonnnoooon-
> int:-200 ddddeddhi--jkkl---nnnnnnnnnnnonnnnnnnn-
> int:40000 ddddeddhi--jkkl---oooooooonnnonnnoooon-
> int:70000 ddddeddhi--jkkl---ooooooooonnonnnoooon-
> int:3000000000 hhhhehhhi--jkkl---oooooooooononnnoooon-
> int:-3000000000 eeeeeeeei--jkkl---nnnnnnnnnnnnnnnnnnnn-
> int:1099511627776 eeeeeeeei--jkkl---oooooooooooonnnoooon-
> int:9223372036854775808 iiiiiiiii--jkkl---ooooooooooooonnoooon-
> int:18446744073709551616 ------------------oooooooooooooonoooon-
> float:0000000000000000 kkkkkkkkkkkkkkl---nnnnonnonnnonnnnnonn-
> float:3fe0000000000000 kkkkkkkkkkkkkkl---noononnonnnonnnonoon-
> float:bfe0000000000000 kkkkkkkkkkkkkkl---nnnnonnonnnonnnnnnnn-
> float:37a16c262777579c lllllllll!!llll---noononnonnnonnnononn-
> float:7e37e43c8800759c lllllllll!!llll---ooooooooooooooooooon-
> none ---------------------------------------
# gt
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | cmpi.ugt i1
= b int1 | cmpi.sgt i8
= c int1 | cmpi.sgt i16
= d int1 | cmpi.sgt i32
= e int1 | cmpi.sgt i64
= f int1 | cmpi.ugt i8
= g int1 | cmpi.ugt i16
= h int1 | cmpi.ugt i32
= i int1 | cmpi.ugt i64
= j int1 | cmpf.ogt f16
= k int1 | cmpf.ogt f32
= l int1 | cmpf.ogt f64
= m int1 | cmpf.ogt bf16
= n K bool:0
= o K bool:1
> int1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int8 bbcdefghi--jkkl---bbddddddddheei-kkkll-
> int16 cccdecghi--jkkl---ccddddddddheei-kkkll-
> int32 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int64 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> uint8 ffcdefghi--jkkl---ffddddddddheei-kkkll-
> uint16 gggdegghi--jkkl---ggddddddddheei-kkkll-
> uint32 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> uint64 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> fp8e4nv ---------!jjkk!------------------kkk!!-
> fp8e5 ---------j!jkk!------------------kkk!!-
> fp16 jjjjjjjjjjjjjkl---jjjjjjjjjjjjjj-kkkll-
> bf16 kkkkkkkkkkkjmkl---kkkkkkkkkkkkkk-kkkll-
> fp32 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp64 lllllllll!!llll---llllllllllllll-lllll-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi--jkkl---noononnonnnonnnoooon-
> bool:0 abcdefghi--jkkl---nnnnonnonnnonnnnnonn-
> int:0 ddddeddhi--jkkl---nnnnonnonnnonnnnnonn-
> int:1 ddddeddhi--jkkl---noononnonnnonnnoooon-
> int:-1 ddddeddhi--jkkl---nnnnnnnonnnonnnnnnnn-
> int:100 ddddeddhi--jkkl---ooooonnonnnonnnoooon-
> int:200 ddddeddhi--jkkl---oooooononnnonnnoooon-
> int:-200 ddddeddhi--jkkl---nnnnnnnnnnnonnnnnnnn-
> int:40000 ddddeddhi--jkkl---oooooooonnnonnnoooon-
> int:70000 ddddeddhi--jkkl---ooooooooonnonnnoooon-
> int:3000000000 hhhhehhhi--jkkl---oooooooooononnnoooon-
> int:-3000000000 eeeeeeeei--jkkl---nnnnnnnnnnnnnnnnnnnn-
> int:1099511627776 eeeeeeeei--jkkl---oooooooooooonnnoooon-
> int:9223372036854775808 iiiiiiiii--jkkl---ooooooooooooonnoooon-
> int:18446744073709551616 ------------------oooooooooooooonoooon-
> float:0000000000000000 kkkkkkkkkkkkkkl---nnnnonnonnnonnnnnonn-
> float:3fe0000000000000 kkkkkkkkkkkkkkl---noononnonnnonnnonoon-
> float:bfe0000000000000 kkkkkkkkkkkkkkl---nnnnonnonnnonnnnnnnn-
> float:37a16c262777579c lllllllll!!llll---noononnonnnonnnononn-
> float:7e37e43c8800759c lllllllll!!llll---ooooooooooooooooooon-
> none ---------------------------------------
# ge
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | cmpi.uge i1
= b int1 | cmpi.sge i8
= c int1 | cmpi.sge i16
= d int1 | cmpi.sge i32
= e int1 | cmpi.sge i64
= f int1 | cmpi.uge i8
= g int1 | cmpi.uge i16
= h int1 | cmpi.uge i32
= i int1 | cmpi.uge i64
= j int1 | cmpf.oge f16
= k int1 | cmpf.oge f32
= l int1 | cmpf.oge f64
= m int1 | cmpf.oge bf16
= n K bool:1
= o K bool:0
> int1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int8 bbcdefghi--jkkl---bbddddddddheei-kkkll-
> int16 cccdecghi--jkkl---ccddddddddheei-kkkll-
> int32 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int64 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> uint8 ffcdefghi--jkkl---ffddddddddheei-kkkll-
> uint16 gggdegghi--jkkl---ggddddddddheei-kkkll-
> uint32 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> uint64 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> fp8e4nv ---------!jjkk!------------------kkk!!-
> fp8e5 ---------j!jkk!------------------kkk!!-
> fp16 jjjjjjjjjjjjjkl---jjjjjjjjjjjjjj-kkkll-
> bf16 kkkkkkkkkkkjmkl---kkkkkkkkkkkkkk-kkkll-
> fp32 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp64 lllllllll!!llll---llllllllllllll-lllll-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi--jkkl---nnnnnoonooonooonnnno-
> bool:0 abcdefghi--jkkl---onnonoonooonooononoo-
> int:0 ddddeddhi--jkkl---onnonoonooonooononoo-
> int:1 ddddeddhi--jkkl---nnnnnoonooonooonnnno-
> int:-1 ddddeddhi--jkkl---oooonoonooonoooooooo-
> int:100 ddddeddhi--jkkl---nnnnnnonooonooonnnno-
> int:200 ddddeddhi--jkkl---nnnnnnnnooonooonnnno-
> int:-200 ddddeddhi--jkkl---ooooooonooonoooooooo-
> int:40000 ddddeddhi--jkkl---nnnnnnnnnoonooonnnno-
> int:70000 ddddeddhi--jkkl---nnnnnnnnnnonooonnnno-
> int:3000000000 hhhhehhhi--jkkl---nnnnnnnnnnnnooonnnno-
> int:-3000000000 eeeeeeeei--jkkl---ooooooooooonoooooooo-
> int:1099511627776 eeeeeeeei--jkkl---nnnnnnnnnnnnnoonnnno-
> int:9223372036854775808 iiiiiiiii--jkkl---nnnnnnnnnnnnnnonnnno-
> int:18446744073709551616 ------------------nnnnnnnnnnnnnnnnnnno-
> float:0000000000000000 kkkkkkkkkkkkkkl---onnonoonooonooononoo-
> float:3fe0000000000000 kkkkkkkkkkkkkkl---onnonoonooonooonnnno-
> float:bfe0000000000000 kkkkkkkkkkkkkkl---oooonoonooonooooonoo-
> float:37a16c262777579c lllllllll!!llll---onnonoonooonooononno-
> float:7e37e43c8800759c lllllllll!!llll---nnnnnnnnnnnnnnnnnnnn-
> none ---------------------------------------
# eq
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | cmpi.eq i1
= b int1 | cmpi.eq i8
= c int1 | cmpi.eq i16
= d int1 | cmpi.eq i32
= e int1 | cmpi.eq i64
= f int1 | cmpf.oeq f16
= g int1 | cmpf.oeq f32
= h int1 | cmpf.oeq f64
= i int1 | cmpf.oeq bf16
= j K bool:1
= k K bool:0
> int1 abcdebcde--fggh---aadddddddddeee-ggghh-
> int8 bbcdebcde--fggh---bbdddddddddeee-ggghh-
> int16 cccdeccde--fggh---ccdddddddddeee-ggghh-
> int32 ddddeddde--fggh---dddddddddddeee-ggghh-
> int64 eeeeeeeee--fggh---eeeeeeeeeeeeee-ggghh-
> uint8 bbcdebcde--fggh---bbdddddddddeee-ggghh-
> uint16 cccdeccde--fggh---ccdddddddddeee-ggghh-
> uint32 ddddeddde--fggh---dddddddddddeee-ggghh-
> uint64 eeeeeeeee--fggh---eeeeeeeeeeeeee-ggghh-
> fp8e4nv ---------!ffgg!------------------ggg!!-
> fp8e5 ---------f!fgg!------------------ggg!!-
> fp16 fffffffffffffgh---ffffffffffffff-ggghh-
> bf16 gggggggggggfigh---gggggggggggggg-ggghh-
> fp32 ggggggggggggggh---gggggggggggggg-ggghh-
> fp64 hhhhhhhhh!!hhhh---hhhhhhhhhhhhhh-hhhhh-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdebcde--fggh---jkkjkkkkkkkkkkkkkkkkk
> bool:0 abcdebcde--fggh---kjjkkkkkkkkkkkkjkkkkk
> int:0 ddddeddde--fggh---kjjkkkkkkkkkkkkjkkkkk
> int:1 ddddeddde--fggh---jkkjkkkkkkkkkkkkkkkkk
> int:-1 ddddeddde--fggh---kkkkjkkkkkkkkkkkkkkkk
> int:100 ddddeddde--fggh---kkkkkjkkkkkkkkkkkkkkk
> int:200 ddddeddde--fggh---kkkkkkjkkkkkkkkkkkkkk
> int:-200 ddddeddde--fggh---kkkkkkkjkkkkkkkkkkkkk
> int:40000 ddddeddde--fggh---kkkkkkkkjkkkkkkkkkkkk
> int:70000 ddddeddde--fggh---kkkkkkkkkjkkkkkkkkkkk
> int:3000000000 ddddeddde--fggh---kkkkkkkkkkjkkkkkkkkkk
> int:-3000000000 eeeeeeeee--fggh---kkkkkkkkkkkjkkkkkkkkk
> int:1099511627776 eeeeeeeee--fggh---kkkkkkkkkkkkjkkkkkkkk
> int:9223372036854775808 eeeeeeeee--fggh---kkkkkkkkkkkkkjkkkkkkk
> int:18446744073709551616 ------------------kkkkkkkkkkkkkkjkkkkkk
> float:0000000000000000 ggggggggggggggh---kjjkkkkkkkkkkkkjkkkkk
> float:3fe0000000000000 ggggggggggggggh---kkkkkkkkkkkkkkkkjkkkk
> float:bfe0000000000000 ggggggggggggggh---kkkkkkkkkkkkkkkkkjkkk
> float:37a16c262777579c hhhhhhhhh!!hhhh---kkkkkkkkkkkkkkkkkkjkk
> float:7e37e43c8800759c hhhhhhhhh!!hhhh---kkkkkkkkkkkkkkkkkkkjk
> none ------------------kkkkkkkkkkkkkkkkkkkkj
# ne
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | cmpi.ne i1
= b int1 | cmpi.ne i8
= c int1 | cmpi.ne i16
= d int1 | cmpi.ne i32
= e int1 | cmpi.ne i64
= f int1 | cmpf.une f16
= g int1 | cmpf.une f32
= h int1 | cmpf.une f64
= i int1 | cmpf.une bf16
= j K bool:0
= k K bool:1
> int1 abcdebcde--fggh---aadddddddddeee-ggghh-
> int8 bbcdebcde--fggh---bbdddddddddeee-ggghh-
> int16 cccdeccde--fggh---ccdddddddddeee-ggghh-
> int32 ddddeddde--fggh---dddddddddddeee-ggghh-
> int64 eeeeeeeee--fggh---eeeeeeeeeeeeee-ggghh-
> uint8 bbcdebcde--fggh---bbdddddddddeee-ggghh-
> uint16 cccdeccde--fggh---ccdddddddddeee-ggghh-
> uint32 ddddeddde--fggh---dddddddddddeee-ggghh-
> uint64 eeeeeeeee--fggh---eeeeeeeeeeeeee-ggghh-
> fp8e4nv ---------!ffgg!------------------ggg!!-
> fp8e5 ---------f!fgg!------------------ggg!!-
> fp16 fffffffffffffgh---ffffffffffffff-ggghh-
> bf16 gggggggggggfigh---gggggggggggggg-ggghh-
> fp32 ggggggggggggggh---gggggggggggggg-ggghh-
> fp64 hhhhhhhhh!!hhhh---hhhhhhhhhhhhhh-hhhhh-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdebcde--fggh---jkkjkkkkkkkkkkkkkkkkk
> bool:0 abcdebcde--fggh---kjjkkkkkkkkkkkkjkkkkk
> int:0 ddddeddde--fggh---kjjkkkkkkkkkkkkjkkkkk
> int:1 ddddeddde--fggh---jkkjkkkkkkkkkkkkkkkkk
> int:-1 ddddeddde--fggh---kkkkjkkkkkkkkkkkkkkkk
> int:100 ddddeddde--fggh---kkkkkjkkkkkkkkkkkkkkk
> int:200 ddddeddde--fggh---kkkkkkjkkkkkkkkkkkkkk
> int:-200 ddddeddde--fggh---kkkkkkkjkkkkkkkkkkkkk
> int:40000 ddddeddde--fggh---kkkkkkkkjkkkkkkkkkkkk
> int:70000 ddddeddde--fggh---kkkkkkkkkjkkkkkkkkkkk
> int:3000000000 ddddeddde--fggh---kkkkkkkkkkjkkkkkkkkkk
> int:-3000000000 eeeeeeeee--fggh---kkkkkkkkkkkjkkkkkkkkk
> int:1099511627776 eeeeeeeee--fggh---kkkkkkkkkkkkjkkkkkkkk
> int:9223372036854775808 eeeeeeeee--fggh---kkkkkkkkkkkkkjkkkkkkk
> int:18446744073709551616 ------------------kkkkkkkkkkkkkkjkkkkkk
> float:0000000000000000 ggggggggggggggh---kjjkkkkkkkkkkkkjkkkkk
> float:3fe0000000000000 ggggggggggggggh---kkkkkkkkkkkkkkkkjkkkk
> float:bfe0000000000000 ggggggggggggggh---kkkkkkkkkkkkkkkkkjkkk
> float:37a16c262777579c hhhhhhhhh!!hhhh---kkkkkkkkkkkkkkkkkkjkk
> float:7e37e43c8800759c hhhhhhhhh!!hhhh---kkkkkkkkkkkkkkkkkkkjk
> none ------------------kkkkkkkkkkkkkkkkkkkkj
# where
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int1 | select i1
= ab int8 | extui i1 i8;select i8
= ac int16 | extui i1 i16;select i16
= ad int32 | extui i1 i32;select i32
= ae int64 | extui i1 i64;select i64
= af uint8 | extui i1 i8;select i8
= ag uint16 | extui i1 i16;select i16
= ah uint32 | extui i1 i32;select i32
= ai uint64 | extui i1 i64;select i64
= aj fp16 | uitofp i1 f16;select f16
= ak fp32 | uitofp i1 f32;extf bf16 f32;select f32
= al fp32 | uitofp i1 f32;select f32
= am fp64 | uitofp i1 f64;select f64
= an int8 | select i8
= ao int16 | extsi i8 i16;select i16
= ap int32 | extsi i8 i32;select i32
= aq int64 | extsi i8 i64;select i64
= ar uint8 | select i8
= as uint16 | extsi i8 i16;select i16
= at uint32 | extsi i8 i32;select i32
= au uint64 | extsi i8 i64;select i64
= av fp16 | sitofp i8 f16;select f16
= aw fp32 | sitofp i8 f32;extf bf16 f32;select f32
= ax fp32 | sitofp i8 f32;select f32
= ay fp64 | sitofp i8 f64;select f64
= az int16 | select i16
= aA int32 | extsi i16 i32;select i32
= aB int64 | extsi i16 i64;select i64
= aC int16 | extui i8 i16;select i16
= aD uint16 | select i16
= aE uint32 | extsi i16 i32;select i32
= aF uint64 | extsi i16 i64;select i64
= aG fp16 | sitofp i16 f16;select f16
= aH fp32 | sitofp i16 f32;extf bf16 f32;select f32
= aI fp32 | sitofp i16 f32;select f32
= aJ fp64 | sitofp i16 f64;select f64
= aK int32 | select i32
= aL int64 | extsi i32 i64;select i64
= aM int32 | extui i8 i32;select i32
= aN int32 | extui i16 i32;select i32
= aO uint32 | select i32
= aP uint64 | extsi i32 i64;select i64
= aQ fp16 | sitofp i32 f16;select f16
= aR fp32 | sitofp i32 f32;extf bf16 f32;select f32
= aS fp32 | sitofp i32 f32;select f32
= aT fp64 | sitofp i32 f64;select f64
= aU int64 | select i64
= aV int64 | extui i8 i64;select i64
= aW int64 | extui i16 i64;select i64
= aX int64 | extui i32 i64;select i64
= aY uint64 | select i64
= aZ fp16 | sitofp i64 f16;select f16
= a0 fp32 | sitofp i64 f32;extf bf16 f32;select f32
= a1 fp32 | sitofp i64 f32;select f32
= a2 fp64 | sitofp i64 f64;select f64
= a3 uint16 | extui i8 i16;select i16
= a4 uint32 | extui i8 i32;select i32
= a5 uint64 | extui i8 i64;select i64
= a6 fp16 | uitofp i8 f16;select f16
= a7 fp32 | uitofp i8 f32;extf bf16 f32;select f32
= a8 fp32 | uitofp i8 f32;select f32
= a9 fp64 | uitofp i8 f64;select f64
= ba uint32 | extui i16 i32;select i32
= bb uint64 | extui i16 i64;select i64
= bc fp16 | uitofp i16 f16;select f16
= bd fp32 | uitofp i16 f32;extf bf16 f32;select f32
= be fp32 | uitofp i16 f32;select f32
= bf fp64 | uitofp i16 f64;select f64
= bg uint64 | extui i32 i64;select i64
= bh fp16 | uitofp i32 f16;select f16
= bi fp32 | uitofp i32 f32;extf bf16 f32;select f32
= bj fp32 | uitofp i32 f32;select f32
= bk fp64 | uitofp i32 f64;select f64
= bl fp16 | uitofp i64 f16;select f16
= bm fp32 | uitofp i64 f32;extf bf16 f32;select f32
= bn fp32 | uitofp i64 f32;select f32
= bo fp64 | uitofp i64 f64;select f64
= bp fp8e4nv | select f8E4M3FN
= bq fp16 | fp_to_fp f8E4M3FN f16;fp_to_fp f8E5M2 f16;select f16
= br fp16 | fp_to_fp f8E4M3FN f16;select f16
= bs fp32 | fp_to_fp f8E4M3FN f32;extf bf16 f32;select f32
= bt fp32 | fp_to_fp f8E4M3FN f32;select f32
= bu fp8e4nv | truncf f32 f8E4M3FN;select f8E4M3FN
= bv fp16 | fp_to_fp f8E5M2 f16;fp_to_fp f8E4M3FN f16;select f16
= bw fp8e5 | select f8E5M2
= bx fp16 | fp_to_fp f8E5M2 f16;select f16
= by fp32 | fp_to_fp f8E5M2 f32;extf bf16 f32;select f32
= bz fp32 | fp_to_fp f8E5M2 f32;select f32
= bA fp8e5 | truncf f32 f8E5M2;select f8E5M2
= bB fp16 | select f16
= bC fp16 | extf bf16 f32;truncf f32 f16;select f16
= bD fp32 | extf f16 f32;select f32
= bE fp64 | extf f16 f32;extf f32 f64;select f64
= bF fp32 | extf bf16 f32;uitofp i1 f32;select f32
= bG fp32 | extf bf16 f32;sitofp i8 f32;select f32
= bH fp32 | extf bf16 f32;sitofp i16 f32;select f32
= bI fp32 | extf bf16 f32;sitofp i32 f32;select f32
= bJ fp32 | extf bf16 f32;sitofp i64 f32;select f32
= bK fp32 | extf bf16 f32;uitofp i8 f32;select f32
= bL fp32 | extf bf16 f32;uitofp i16 f32;select f32
= bM fp32 | extf bf16 f32;uitofp i32 f32;select f32
= bN fp32 | extf bf16 f32;uitofp i64 f32;select f32
= bO fp32 | extf bf16 f32;fp_to_fp f8E4M3FN f32;select f32
= bP fp32 | extf bf16 f32;fp_to_fp f8E5M2 f32;select f32
= bQ bf16 | select bf16
= bR fp32 | extf bf16 f32;select f32
= bS fp64 | extf bf16 f32;extf f32 f64;select f64
= bT fp32 | select f32
= bU fp64 | extf f32 f64;select f64
= bV fp64 | select f64
= bW *int32 | select *i32
= bX *fp32 | select *f32
= bY &fp32 | select *tensor<16x32xf32>
> int1 aaabacadaeafagahai----ajakalam------aaaaadadadadadadadadahaeaeai--alalalamam--
> int8 abanaoapaqarasatau----avawaxay------anananananan------------------axaxaxayay--
> int16 acaoazaAaBaCaDaEaF----aGaHaIaJ------azazazazazazazaz--------------aIaIaIaJaJ--
> int32 adapaAaKaLaMaNaOaP----aQaRaSaT------aKaKaKaKaKaKaKaKaKaK----------aSaSaSaTaT--
> int64 aeaqaBaLaUaVaWaXaY----aZa0a1a2------aUaUaUaUaUaUaUaUaUaUaUaUaU----a1a1a1a2a2--
> uint8 afaraCaMaVara3a4a5----a6a7a8a9------arararar--arar----------------a8a8a8a9a9--
> uint16 agasaDaNaWa3aDbabb----bcbdbebf------aDaDaDaD--aDaD--aD------------bebebebfbf--
> uint32 ahataEaOaXa4baaObg----bhbibjbk------aOaOaOaO--aOaO--aOaOaO--------bjbjbjbkbk--
> uint64 aiauaFaPaYa5bbbgaY----blbmbnbo------aYaYaYaY--aYaY--aYaYaY--aYaY--bnbnbnbobo--
> fp8e4nv ------------------bpbqbrbsbt!!------bubpbpbubu!!!!!!!!!!!!!!!!!!--bpbubu!!!!--
> fp8e5 ------------------bvbwbxbybz!!------bAbwbwbAbA!!!!!!!!!!!!!!!!!!--bwbAbA!!bA--
> fp16 ajavaGaQaZa6bcbhblbrbxbBbCbDbE------bBbBbBbBbBbBbBbBbBbBbBbBbBbB--bBbBbBbBbB--
> bf16 bFbGbHbIbJbKbLbMbNbObPbCbQbRbS------bQbQbQbQbQbQbQbQbQbQbQbQbQbQ--bQbQbQbQbQ--
> fp32 alaxaIaSa1a8bebjbnbtbzbDbRbTbU------bTbTbTbTbTbTbTbTbTbTbTbTbTbT--bTbTbTbTbT--
> fp64 amayaJaTa2a9bfbkbo!!!!bEbSbUbV------bVbVbVbVbVbVbVbVbVbVbVbVbVbV--bVbVbVbVbV--
> *int32 ------------------------------bW----------------------------------------------
> *fp32 --------------------------------bX--------------------------------------------
> &fp32 ----------------------------------bY------------------------------------------
> bool:1 aaanazaKaUaraDaOaYbubAbBbQbTbV------aaaaaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> bool:0 aaanazaKaUaraDaOaYbpbwbBbQbTbV------aaaaaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> int:0 adanazaKaUaraDaOaYbpbwbBbQbTbV------aKaKaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> int:1 adanazaKaUaraDaOaYbubAbBbQbTbV------aKaKaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> int:-1 adanazaKaU--------bubAbBbQbTbV------aKaKaKaKaKaKaKaKaKaK--aUaU----bTbTbTbVbV--
> int:100 adanazaKaUaraDaOaY!!!!bBbQbTbV------aKaKaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> int:200 ad--azaKaUaraDaOaY!!!!bBbQbTbV------aKaKaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> int:-200 ad--azaKaU--------!!!!bBbQbTbV------aKaKaKaKaKaKaKaKaKaK--aUaU----bTbTbTbVbV--
> int:40000 ad----aKaU--aDaOaY!!!!bBbQbTbV------aKaKaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> int:70000 ad----aKaU----aOaY!!!!bBbQbTbV------aKaKaKaKaKaKaKaKaKaKaOaUaUaY--bTbTbTbVbV--
> int:3000000000 ah------aU----aOaY!!!!bBbQbTbV------aOaOaOaO--aOaO--aOaOaOaUaUaY--bTbTbTbVbV--
> int:-3000000000 ae------aU--------!!!!bBbQbTbV------aUaUaUaUaUaUaUaUaUaUaUaUaU----bTbTbTbVbV--
> int:1099511627776 ae------aU------aY!!!!bBbQbTbV------aUaUaUaUaUaUaUaUaUaUaUaUaUaY--bTbTbTbVbV--
> int:9223372036854775808 ai--------------aY!!!!bBbQbTbV------aYaYaYaY--aYaY--aYaYaY--aYaY--bTbTbTbVbV--
> int:18446744073709551616 ------------------------------------------------------------------------------
> float:0000000000000000 alaxaIaSa1a8bebjbnbpbwbBbQbTbV------bTbTbTbTbTbTbTbTbTbTbTbTbTbT--bTbTbTbVbV--
> float:3fe0000000000000 alaxaIaSa1a8bebjbnbubAbBbQbTbV------bTbTbTbTbTbTbTbTbTbTbTbTbTbT--bTbTbTbVbV--
> float:bfe0000000000000 alaxaIaSa1a8bebjbnbubAbBbQbTbV------bTbTbTbTbTbTbTbTbTbTbTbTbTbT--bTbTbTbVbV--
> float:37a16c262777579c amayaJaTa2a9bfbkbo!!!!bBbQbTbV------bVbVbVbVbVbVbVbVbVbVbVbVbVbV--bVbVbVbVbV--
> float:7e37e43c8800759c amayaJaTa2a9bfbkbo!!bAbBbQbTbV------bVbVbVbVbVbVbVbVbVbVbVbVbVbV--bVbVbVbVbV--
> none ------------------------------------------------------------------------------
# minimum
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | minui i1
= b int8 | minsi i8
= c int16 | minsi i16
= d int32 | minsi i32
= e int64 | minsi i64
= f uint8 | minui i8
= g uint16 | minui i16
= h uint32 | minui i32
= i uint64 | minui i64
= j fp16 | minnumf f16
= k fp32 | minnumf f32
= l fp64 | minnumf f64
= m fp8e4nv | minnumf f8E4M3FN
= n fp8e5 | minnumf f8E5M2
> int1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int8 bbcdefghi--jkkl---bbddddddddheei-kkkll-
> int16 cccdecghi--jkkl---ccddddddddheei-kkkll-
> int32 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int64 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> uint8 ffcdefghi--jkkl---ffddddddddheei-kkkll-
> uint16 gggdegghi--jkkl---ggddddddddheei-kkkll-
> uint32 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> uint64 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> fp8e4nv ---------mjjkk!------------------kkk!!-
> fp8e5 ---------jnjkk!------------------kkk!!-
> fp16 jjjjjjjjjjjjkkl---jjjjjjjjjjjjjj-kkkll-
> bf16 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp32 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp64 lllllllll!!llll---llllllllllllll-lllll-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> bool:0 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int:0 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:1 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:-1 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:100 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:200 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:-200 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:40000 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:70000 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:3000000000 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> int:-3000000000 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> int:1099511627776 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> int:9223372036854775808 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> float:3fe0000000000000 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> float:bfe0000000000000 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> float:37a16c262777579c lllllllll!!llll---llllllllllllll-lllll-
> float:7e37e43c8800759c lllllllll!!llll---llllllllllllll-lllll-
> none ---------------------------------------
# maximum
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | maxui i1
= b int8 | maxsi i8
= c int16 | maxsi i16
= d int32 | maxsi i32
= e int64 | maxsi i64
= f uint8 | maxui i8
= g uint16 | maxui i16
= h uint32 | maxui i32
= i uint64 | maxui i64
= j fp16 | maxnumf f16
= k fp32 | maxnumf f32
= l fp64 | maxnumf f64
= m fp8e4nv | maxnumf f8E4M3FN
= n fp8e5 | maxnumf f8E5M2
> int1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int8 bbcdefghi--jkkl---bbddddddddheei-kkkll-
> int16 cccdecghi--jkkl---ccddddddddheei-kkkll-
> int32 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int64 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> uint8 ffcdefghi--jkkl---ffddddddddheei-kkkll-
> uint16 gggdegghi--jkkl---ggddddddddheei-kkkll-
> uint32 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> uint64 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> fp8e4nv ---------mjjkk!------------------kkk!!-
> fp8e5 ---------jnjkk!------------------kkk!!-
> fp16 jjjjjjjjjjjjkkl---jjjjjjjjjjjjjj-kkkll-
> bf16 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp32 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp64 lllllllll!!llll---llllllllllllll-lllll-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> bool:0 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int:0 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:1 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:-1 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:100 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:200 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:-200 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:40000 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:70000 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int:3000000000 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> int:-3000000000 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> int:1099511627776 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> int:9223372036854775808 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> float:3fe0000000000000 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> float:bfe0000000000000 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> float:37a16c262777579c lllllllll!!llll---llllllllllllll-lllll-
> float:7e37e43c8800759c lllllllll!!llll---llllllllllllll-lllll-
> none ---------------------------------------
# min
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | minui i1
= b int8 | minsi i8
= c int16 | minsi i16
= d int32 | minsi i32
= e int64 | minsi i64
= f uint8 | minui i8
= g uint16 | minui i16
= h uint32 | minui i32
= i uint64 | minui i64
= j fp16 | minnumf f16
= k fp32 | minnumf f32
= l fp64 | minnumf f64
= m fp8e4nv | minnumf f8E4M3FN
= n fp8e5 | minnumf f8E5M2
= o K bool:1
= p K bool:0
= q K int:0
= r K int:-1
= s K int:-200
= t K int:-3000000000
= u K float:0000000000000000
= v K float:3fe0000000000000
= w K float:bfe0000000000000
= x K float:37a16c262777579c
= y K int:1
= z K int:100
= A K int:200
= B K int:40000
= C K int:70000
= D K int:3000000000
= E K int:1099511627776
= F K int:9223372036854775808
= G K int:18446744073709551616
= H K float:7e37e43c8800759c
> int1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int8 bbcdefghi--jkkl---bbddddddddheei-kkkll-
> int16 cccdecghi--jkkl---ccddddddddheei-kkkll-
> int32 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int64 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> uint8 ffcdefghi--jkkl---ffddddddddheei-kkkll-
> uint16 gggdegghi--jkkl---ggddddddddheei-kkkll-
> uint32 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> uint64 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> fp8e4nv ---------mjjkk!------------------kkk!!-
> fp8e5 ---------jnjkk!------------------kkk!!-
> fp16 jjjjjjjjjjjjkkl---jjjjjjjjjjjjjj-kkkll-
> bf16 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp32 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp64 lllllllll!!llll---llllllllllllll-lllll-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi--jkkl---opqoroosoootooouvwxo-
> bool:0 abcdefghi--jkkl---pppprppsppptpppppwpp-
> int:0 ddddeddhi--jkkl---qqqqrqqsqqqtqqqqqwqq-
> int:1 ddddeddhi--jkkl---ypqyryysyyytyyyuvwxy-
> int:-1 ddddeddhi--jkkl---rrrrrrrsrrrtrrrrrrrr-
> int:100 ddddeddhi--jkkl---opqyrzzszzztzzzuvwxz-
> int:200 ddddeddhi--jkkl---opqyrzAsAAAtAAAuvwxA-
> int:-200 ddddeddhi--jkkl---ssssssssssstssssssss-
> int:40000 ddddeddhi--jkkl---opqyrzAsBBBtBBBuvwxB-
> int:70000 ddddeddhi--jkkl---opqyrzAsBCCtCCCuvwxC-
> int:3000000000 hhhhehhhi--jkkl---opqyrzAsBCDtDDDuvwxD-
> int:-3000000000 eeeeeeeei--jkkl---tttttttttttttttttttt-
> int:1099511627776 eeeeeeeei--jkkl---opqyrzAsBCDtEEEuvwxE-
> int:9223372036854775808 iiiiiiiii--jkkl---opqyrzAsBCDtEFFuvwxF-
> int:18446744073709551616 ------------------opqyrzAsBCDtEFGuvwxG-
> float:0000000000000000 kkkkkkkkkkkkkkl---uuuuruusuuutuuuuuwuu-
> float:3fe0000000000000 kkkkkkkkkkkkkkl---vpqvrvvsvvvtvvvuvwxv-
> float:bfe0000000000000 kkkkkkkkkkkkkkl---wwwwrwwswwwtwwwwwwww-
> float:37a16c262777579c lllllllll!!llll---xpqxrxxsxxxtxxxuxwxx-
> float:7e37e43c8800759c lllllllll!!llll---opqyrzAsBCDtEFGuvwxH-
> none ---------------------------------------
# max
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | maxui i1
= b int8 | maxsi i8
= c int16 | maxsi i16
= d int32 | maxsi i32
= e int64 | maxsi i64
= f uint8 | maxui i8
= g uint16 | maxui i16
= h uint32 | maxui i32
= i uint64 | maxui i64
= j fp16 | maxnumf f16
= k fp32 | maxnumf f32
= l fp64 | maxnumf f64
= m fp8e4nv | maxnumf f8E4M3FN
= n fp8e5 | maxnumf f8E5M2
= o K bool:1
= p K int:100
= q K int:200
= r K int:40000
= s K int:70000
= t K int:3000000000
= u K int:1099511627776
= v K int:9223372036854775808
= w K int:18446744073709551616
= x K float:7e37e43c8800759c
= y K bool:0
= z K int:1
= A K float:3fe0000000000000
= B K float:37a16c262777579c
= C K int:0
= D K int:-1
= E K float:0000000000000000
= F K float:bfe0000000000000
= G K int:-200
= H K int:-3000000000
> int1 abcdefghi--jkkl---aaddddddddheei-kkkll-
> int8 bbcdefghi--jkkl---bbddddddddheei-kkkll-
> int16 cccdecghi--jkkl---ccddddddddheei-kkkll-
> int32 ddddeddhi--jkkl---ddddddddddheei-kkkll-
> int64 eeeeeeeei--jkkl---eeeeeeeeeeeeei-kkkll-
> uint8 ffcdefghi--jkkl---ffddddddddheei-kkkll-
> uint16 gggdegghi--jkkl---ggddddddddheei-kkkll-
> uint32 hhhhehhhi--jkkl---hhhhhhhhhhheei-kkkll-
> uint64 iiiiiiiii--jkkl---iiiiiiiiiiiiii-kkkll-
> fp8e4nv ---------mjjkk!------------------kkk!!-
> fp8e5 ---------jnjkk!------------------kkk!!-
> fp16 jjjjjjjjjjjjkkl---jjjjjjjjjjjjjj-kkkll-
> bf16 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp32 kkkkkkkkkkkkkkl---kkkkkkkkkkkkkk-kkkll-
> fp64 lllllllll!!llll---llllllllllllll-lllll-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdefghi--jkkl---ooooopqorstouvwoooox-
> bool:0 abcdefghi--jkkl---oyyzypqyrstyuvwyAyBx-
> int:0 ddddeddhi--jkkl---oCCzCpqCrstCuvwCACBx-
> int:1 ddddeddhi--jkkl---zzzzzpqzrstzuvwzzzzx-
> int:-1 ddddeddhi--jkkl---oyCzDpqDrstDuvwEAFBx-
> int:100 ddddeddhi--jkkl---ppppppqprstpuvwppppx-
> int:200 ddddeddhi--jkkl---qqqqqqqqrstquvwqqqqx-
> int:-200 ddddeddhi--jkkl---oyCzDpqGrstGuvwEAFBx-
> int:40000 ddddeddhi--jkkl---rrrrrrrrrstruvwrrrrx-
> int:70000 ddddeddhi--jkkl---sssssssssstsuvwssssx-
> int:3000000000 hhhhehhhi--jkkl---ttttttttttttuvwttttx-
> int:-3000000000 eeeeeeeei--jkkl---oyCzDpqGrstHuvwEAFBx-
> int:1099511627776 eeeeeeeei--jkkl---uuuuuuuuuuuuuvwuuuux-
> int:9223372036854775808 iiiiiiiii--jkkl---vvvvvvvvvvvvvvwvvvvx-
> int:18446744073709551616 ------------------wwwwwwwwwwwwwwwwwwwx-
> float:0000000000000000 kkkkkkkkkkkkkkl---oEEzEpqErstEuvwEAEBx-
> float:3fe0000000000000 kkkkkkkkkkkkkkl---oAAzApqArstAuvwAAAAx-
> float:bfe0000000000000 kkkkkkkkkkkkkkl---oyCzFpqFrstFuvwEAFBx-
> float:37a16c262777579c lllllllll!!llll---oBBzBpqBrstBuvwBABBx-
> float:7e37e43c8800759c lllllllll!!llll---xxxxxxxxxxxxxxxxxxxx-
> none ---------------------------------------
# fdiv
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a fp32 | divf f32
= b fp64 | divf f64
> int1 ---------------------------------------
> int8 ---------------------------------------
> int16 ---------------------------------------
> int32 ---------------------------------------
> int64 ---------------------------------------
> uint8 ---------------------------------------
> uint16 ---------------------------------------
> uint32 ---------------------------------------
> uint64 ---------------------------------------
> fp8e4nv ---------!-----------------------------
> fp8e5 ----------!----------------------------
> fp16 -----------!---------------------------
> bf16 ------------!--------------------------
> fp32 -------------a-------------------aaa---
> fp64 --------------b---------------------bb-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 ---------------------------------------
> bool:0 ---------------------------------------
> int:0 ---------------------------------------
> int:1 ---------------------------------------
> int:-1 ---------------------------------------
> int:100 ---------------------------------------
> int:200 ---------------------------------------
> int:-200 ---------------------------------------
> int:40000 ---------------------------------------
> int:70000 ---------------------------------------
> int:3000000000 ---------------------------------------
> int:-3000000000 ---------------------------------------
> int:1099511627776 ---------------------------------------
> int:9223372036854775808 ---------------------------------------
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 -------------a-------------------aaa---
> float:3fe0000000000000 -------------a-------------------aaa---
> float:bfe0000000000000 -------------a-------------------aaa---
> float:37a16c262777579c --------------b---------------------bb-
> float:7e37e43c8800759c --------------b---------------------bb-
> none ---------------------------------------
# div_rn
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a fp32 | precise_divf f32
> int1 ---------------------------------------
> int8 ---------------------------------------
> int16 ---------------------------------------
> int32 ---------------------------------------
> int64 ---------------------------------------
> uint8 ---------------------------------------
> uint16 ---------------------------------------
> uint32 ---------------------------------------
> uint64 ---------------------------------------
> fp8e4nv ---------------------------------------
> fp8e5 ---------------------------------------
> fp16 ---------------------------------------
> bf16 ---------------------------------------
> fp32 -------------a----aaaaaaaaaaaaaa-aaa!!-
> fp64 ---------------------------------------
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 -------------a-------------------aaa!!-
> bool:0 -------------a-------------------aaa!!-
> int:0 -------------a-------------------aaa!!-
> int:1 -------------a-------------------aaa!!-
> int:-1 -------------a-------------------aaa!!-
> int:100 -------------a-------------------aaa!!-
> int:200 -------------a-------------------aaa!!-
> int:-200 -------------a-------------------aaa!!-
> int:40000 -------------a-------------------aaa!!-
> int:70000 -------------a-------------------aaa!!-
> int:3000000000 -------------a-------------------aaa!!-
> int:-3000000000 -------------a-------------------aaa!!-
> int:1099511627776 -------------a-------------------aaa!!-
> int:9223372036854775808 -------------a-------------------aaa!!-
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 -------------a----aaaaaaaaaaaaaa-aaa!!-
> float:3fe0000000000000 -------------a----aaaaaaaaaaaaaa-aaa!!-
> float:bfe0000000000000 -------------a----aaaaaaaaaaaaaa-aaa!!-
> float:37a16c262777579c -------------!----!!!!!!!!!!!!!!-!!!!!-
> float:7e37e43c8800759c -------------!----!!!!!!!!!!!!!!-!!!!!-
> none ---------------------------------------
# umulhi
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int32 | mulhiui i32
= b int64 | mulhiui i64
= c uint32 | mulhiui i32
= d uint64 | mulhiui i64
> int1 ---------------------------------------
> int8 ---------------------------------------
> int16 ---------------------------------------
> int32 ---ab--cd---------aaaaaaaaaacbbd-------
> int64 ---bb--bd---------bbbbbbbbbbbbbd-------
> uint8 ---------------------------------------
> uint16 ---------------------------------------
> uint32 ---cb--cd---------cccccccccccbbd-------
> uint64 ---dd--dd---------dddddddddddddd-------
> fp8e4nv ---------------------------------------
> fp8e5 ---------------------------------------
> fp16 ---------------------------------------
> bf16 ---------------------------------------
> fp32 ---------------------------------------
> fp64 ---------------------------------------
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 ---ab--cd---------!!aaaaaaaacbbd-------
> bool:0 ---ab--cd---------!!aaaaaaaacbbd-------
> int:0 ---ab--cd---------aaaaaaaaaacbbd-------
> int:1 ---ab--cd---------aaaaaaaaaacbbd-------
> int:-1 ---ab--cd---------aaaaaaaaaacbbd-------
> int:100 ---ab--cd---------aaaaaaaaaacbbd-------
> int:200 ---ab--cd---------aaaaaaaaaacbbd-------
> int:-200 ---ab--cd---------aaaaaaaaaacbbd-------
> int:40000 ---ab--cd---------aaaaaaaaaacbbd-------
> int:70000 ---ab--cd---------aaaaaaaaaacbbd-------
> int:3000000000 ---cb--cd---------cccccccccccbbd-------
> int:-3000000000 ---bb--bd---------bbbbbbbbbbbbbd-------
> int:1099511627776 ---bb--bd---------bbbbbbbbbbbbbd-------
> int:9223372036854775808 ---dd--dd---------dddddddddddddd-------
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 ---------------------------------------
> float:3fe0000000000000 ---------------------------------------
> float:bfe0000000000000 ---------------------------------------
> float:37a16c262777579c ---------------------------------------
> float:7e37e43c8800759c ---------------------------------------
> none ---------------------------------------
# cdiv
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= aa int8
= ab int16
= ac int32
= ad int64
= ae uint8
= af uint16
= ag uint32
= ah uint64
= ai K int:1
= aj K float:3ff0000000000000
= ak K float:0000000000000000
= al K int:0
= am K int:2
= an K float:bff0000000000000
= ao K float:4008000000000000
= ap K float:c83d6329f1c35ca5
= aq K int:-1
= ar K int:3
= as K float:c008000000000000
= at K float:4014000000000000
= au K float:c84d6329f1c35ca5
= av K int:100
= aw K int:-98
= ax K float:4068e00000000000
= ay K float:c068a00000000000
= az K float:48a6bab270fd19a8
= aA K int:200
= aB K int:-198
= aC K float:4078f00000000000
= aD K float:c078d00000000000
= aE K float:48b6d8159aeedd05
= aF K int:-200
= aG K int:202
= aH K int:-2
= aI K float:c079100000000000
= aJ K float:4079300000000000
= aK K float:c8b712dbeed263be
= aL K int:40000
= aM K int:-39998
= aN K int:400
= aO K int:-199
= aP K float:40f387f000000000
= aQ K float:c0f387d000000000
= aR K float:4931efa8f6a58b89
= aS K int:70000
= aT K int:-69998
= aU K int:700
= aV K int:350
= aW K int:-349
= aX K float:410116f800000000
= aY K float:c10116e800000000
= aZ K float:493f637dba012981
= a0 K int:3000000000
= a1 K int:-2999999998
= a2 K int:30000000
= a3 K int:15000000
= a4 K int:-14999999
= a5 K int:75000
= a6 K int:42858
= a7 K float:41f65a0bbff00000
= a8 K float:c1f65a0bbfd00000
= a9 K float:4a3486de867a48c2
= ba K int:-3000000000
= bb K int:3000000002
= bc K int:-30000000
= bd K int:-15000000
= be K int:15000001
= bf K int:-75000
= bg K int:-42857
= bh K float:c1f65a0bc0100000
= bi K float:41f65a0bc0300000
= bj K float:ca3486de86b50f16
= bk K int:1099511627776
= bl K int:-1099511627774
= bm K int:10995116278
= bn K int:5497558139
= bo K int:-5497558138
= bp K int:27487791
= bq K int:15707309
= br K int:367
= bs K int:-366
= bt K float:427ffffffffff000
= bu K float:c27fffffffffd000
= bv K float:4abd6329f1c33f42
= bw K int:9223372036854775808
= bx K int:-9223372036854775806
= by K int:92233720368547759
= bz K int:46116860184273880
= bA K int:-46116860184273879
= bB K int:230584300921370
= bC K int:131762457669354
= bD K int:3074457346
= bE K int:-3074457345
= bF K int:8388608
= bG K float:43f0000000000000
= bH K float:c3f0000000000000
= bI K float:4c2d6329f1c35ca5
= bJ K int:18446744073709551616
= bK K int:-18446744073709551614
= bL K int:184467440737095517
= bM K int:-92233720368547758
= bN K int:461168601842739
= bO K int:263524915338708
= bP K int:6148914692
= bQ K int:-6148914691
= bR K int:16777216
= bS K float:4400000000000000
= bT K float:c400000000000000
= bU K float:4c3d6329f1c35ca5
= bV K float:4000000000000000
= bW K float:c82d6329f1c35ca5
= bX K float:c000000000000000
= bY K float:4010000000000000
= bZ K float:c8460a5f7552857c
= b0 K float:7e37e43c8800759c
= b1 K float:fe37e43c8800759c
= b2 K float:7dce94c85c298c4d
= b3 K float:7dbe94c85c298c4d
= b4 K float:fdbe94c85c298c4d
= b5 K float:7d43926bc01a973b
= b6 K float:7d365e32001e63b2
= b7 K float:7c411a2c2ebb054f
= b8 K float:fc411a2c2ebb054f
= b9 K float:7bb7e43c8800759c
= ca K float:7a47e43c8800759c
= cb K float:7a37e43c8800759c
= cc K float:7e47e43c8800759c
= cd K float:fe47e43c8800759c
= ce K float:7ff0000000000000
> int1 --aaabacadaeafagah------------------acacacacacacacacacacagadad----------------
> int8 --aaabacadaeafagah------------------aaaaaaaaaaaa------------------------------
> int16 --ababacad--afagah------------------abababababababab--------------------------
> int32 --acacacad----agah------------------acacacacacacacacacac----------------------
> int64 --adadadad------ah------------------adadadadadadadadadadadadad----------------
> uint8 ----abacadaeafagah------------------ae----ae--aeae----------------------------
> uint16 ------acadafafagah------------------af----af--afaf--af------------------------
> uint32 ag------adagagagah------------------ag----ag--agag--agagag--------------------
> uint64 ah--------ahahahah------------------ah----ah--ahah--ahahah--ahah--------------
> fp8e4nv ------------------------------------------------------------------------------
> fp8e5 ------------------------------------------------------------------------------
> fp16 ------------------------------------------------------------------------------
> bf16 ------------------------------------------------------------------------------
> fp32 ------------------------------------------------------------------------------
> fp64 ------------------------------------------------------------------------------
> *int32 ------------------------------------------------------------------------------
> *fp32 ------------------------------------------------------------------------------
> &fp32 ------------------------------------------------------------------------------
> bool:1 --aaabacadaeafagah------------------ai----aiaiaiaiaiaiaiaiaiaiaiai--ajajakaj--
> bool:0 --aaabacadaeafagah------------------al----alamalalaialalalaialalal--anaoapaj--
> int:0 --aaabacadaeafagah------------------al----alamalalaialalalaialalal--anaoapaj--
> int:1 --aaabacadaeafagah------------------ai----aiaiaiaiaiaiaiaiaiaiaiai--ajajakaj--
> int:-1 --aaabacad--------------------------aq----aqaralalaialalalaialalal--asatauaj--
> int:100 --aaabacadaeafagah------------------av----avawaiaialaiaiaialaiaiai--axayazaj--
> int:200 ----abacadaeafagah------------------aA----aAaBamaialaiaiaialaiaiai--aCaDaEaj--
> int:-200 ----abacad--------------------------aF----aFaGaHaqamalalalaialalal--aIaJaKaj--
> int:40000 ------acad--afagah------------------aL----aLaMaNaAaOaiaiaialaiaiai--aPaQaRaj--
> int:70000 ------acad----agah------------------aS----aSaTaUaVaWamaiaialaiaiai--aXaYaZaj--
> int:3000000000 --------ad----agah------------------a0----a0a1a2a3a4a5a6aialaiaiai--a7a8a9aj--
> int:-3000000000 --------ad--------------------------ba----babbbcbdbebfbgaqamalalal--bhbibjaj--
> int:1099511627776 --------ad------ah------------------bk----bkblbmbnbobpbqbrbsaiaiai--btbubvaj--
> int:9223372036854775808 ----------------ah------------------bw----bwbxbybzbAbBbCbDbEbFaiai--bGbHbIaj--
> int:18446744073709551616 ------------------------------------bJ----bJbKbLbybMbNbObPbQbRamai--bSbTbUaj--
> float:0000000000000000 ------------------------------------ak----akbVakakajakakakajakajaj--anaoapaj--
> float:3fe0000000000000 ------------------------------------ak----akajakakajakakakajakajaj--akbVbWaj--
> float:bfe0000000000000 ------------------------------------an----anbVakakajakakakajakajaj--bXbYbZaj--
> float:37a16c262777579c ------------------------------------ak----akbVakakajakakakajakajaj--anaoapaj--
> float:7e37e43c8800759c ------------------------------------b0----b0b1b2b3b4b5b6b7b8b9cacb--cccdcebV--
> none ------------------------------------------------------------------------------
# ifexp
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1
= b int8
= c int16
= d int32
= e int64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp8e4nv
= k fp8e5
= l fp16
= m bf16
= n fp32
= o fp64
= p *int32
= q *fp32
= r &fp32
> int1 a-----------------aa-------------------
> int8 -b-------------------------------------
> int16 --c------------------------------------
> int32 ---d----------------dddddddd-----------
> int64 ----e------------------------ee--------
> uint8 -----f---------------------------------
> uint16 ------g--------------------------------
> uint32 -------h--------------------h----------
> uint64 --------i----------------------i-------
> fp8e4nv ---------j-----------------------------
> fp8e5 ----------k----------------------------
> fp16 -----------l---------------------------
> bf16 ------------m--------------------------
> fp32 -------------n-------------------nnn---
> fp64 --------------o---------------------oo-
> *int32 ---------------p-----------------------
> *fp32 ----------------q----------------------
> &fp32 -----------------r---------------------
> bool:1 a-----------------aa-------------------
> bool:0 a-----------------aa-------------------
> int:0 ---d----------------dddddddd-----------
> int:1 ---d----------------dddddddd-----------
> int:-1 ---d----------------dddddddd-----------
> int:100 ---d----------------dddddddd-----------
> int:200 ---d----------------dddddddd-----------
> int:-200 ---d----------------dddddddd-----------
> int:40000 ---d----------------dddddddd-----------
> int:70000 ---d----------------dddddddd-----------
> int:3000000000 -------h--------------------h----------
> int:-3000000000 ----e------------------------ee--------
> int:1099511627776 ----e------------------------ee--------
> int:9223372036854775808 --------i----------------------i-------
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 -------------n-------------------nnn---
> float:3fe0000000000000 -------------n-------------------nnn---
> float:bfe0000000000000 -------------n-------------------nnn---
> float:37a16c262777579c --------------o---------------------oo-
> float:7e37e43c8800759c --------------o---------------------oo-
> none ---------------------------------------
# bool_and
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | andi i1
= b int1 | ptr_to_int *i32 i64;cmpi.ne i64;andi i1
= c int1 | ptr_to_int *f32 i64;cmpi.ne i64;andi i1
= d int1
= e K bool:0
= f K int:0
= g K float:0000000000000000
= h K none
= i int8
= j int16
= k int32
= l int64
= m uint8
= n uint16
= o uint32
= p uint64
= q fp8e4nv
= r fp8e5
= s fp16
= t bf16
= u fp32
= v fp64
= w int1 | ptr_to_int *i32 i64;cmpi.ne i64;ptr_to_int *i32 i64;cmpi.ne i64;andi i1
= x int1 | ptr_to_int *i32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;andi i1
= y *int32
= z int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *i32 i64;cmpi.ne i64;andi i1
= A int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;andi i1
= B *fp32
= C &fp32
= D K bool:1
= E K int:1
= F K int:-1
= G K int:100
= H K int:200
= I K int:-200
= J K int:40000
= K K int:70000
= L K int:3000000000
= M K int:-3000000000
= N K int:1099511627776
= O K int:9223372036854775808
= P K int:18446744073709551616
= Q K float:3fe0000000000000
= R K float:bfe0000000000000
= S K float:37a16c262777579c
= T K float:7e37e43c8800759c
> int1 a--------------bc-defddddddddddddgddddh
> int8 ------------------iefiiiiiiiiiiiigiiiih
> int16 ------------------jefjjjjjjjjjjjjgjjjjh
> int32 ------------------kefkkkkkkkkkkkkgkkkkh
> int64 ------------------lefllllllllllllgllllh
> uint8 ------------------mefmmmmmmmmmmmmgmmmmh
> uint16 ------------------nefnnnnnnnnnnnngnnnnh
> uint32 ------------------oefoooooooooooogooooh
> uint64 ------------------pefppppppppppppgpppph
> fp8e4nv ------------------qefqqqqqqqqqqqqgqqqqh
> fp8e5 ------------------refrrrrrrrrrrrrgrrrrh
> fp16 ------------------sefssssssssssssgssssh
> bf16 ------------------tefttttttttttttgtttth
> fp32 ------------------uefuuuuuuuuuuuuguuuuh
> fp64 ------------------vefvvvvvvvvvvvvgvvvvh
> *int32 b--------------wx-yefyyyyyyyyyyyygyyyyh
> *fp32 c--------------zA-BefBBBBBBBBBBBBgBBBBh
> &fp32 ------------------CefCCCCCCCCCCCCgCCCCh
> bool:1 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> bool:0 eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee
> int:0 fffffffffffffffffffffffffffffffffffffff
> int:1 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:-1 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:100 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:200 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:-200 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:40000 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:70000 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:3000000000 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:-3000000000 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:1099511627776 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:9223372036854775808 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> int:18446744073709551616 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> float:0000000000000000 ggggggggggggggggggggggggggggggggggggggg
> float:3fe0000000000000 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> float:bfe0000000000000 dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> float:37a16c262777579c dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> float:7e37e43c8800759c dijklmnopqrstuvyBCDefEFGHIJKLMNOPgQRSTh
> none hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh
# bool_or
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int1 | ori i1
= b int1 | ptr_to_int *i32 i64;cmpi.ne i64;ori i1
= c int1 | ptr_to_int *f32 i64;cmpi.ne i64;ori i1
= d K bool:1
= e int1
= f K int:1
= g K int:-1
= h K int:100
= i K int:200
= j K int:-200
= k K int:40000
= l K int:70000
= m K int:3000000000
= n K int:-3000000000
= o K int:1099511627776
= p K int:9223372036854775808
= q K int:18446744073709551616
= r K float:3fe0000000000000
= s K float:bfe0000000000000
= t K float:37a16c262777579c
= u K float:7e37e43c8800759c
= v int8
= w int16
= x int32
= y int64
= z uint8
= A uint16
= B uint32
= C uint64
= D fp8e4nv
= E fp8e5
= F fp16
= G bf16
= H fp32
= I fp64
= J int1 | ptr_to_int *i32 i64;cmpi.ne i64;ptr_to_int *i32 i64;cmpi.ne i64;ori i1
= K int1 | ptr_to_int *i32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;ori i1
= L *int32
= M int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *i32 i64;cmpi.ne i64;ori i1
= N int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;ori i1
= O *fp32
= P &fp32
= Q K bool:0
= R K int:0
= S K float:0000000000000000
= T K none
> int1 a--------------bc-deefghijklmnopqerstue
> int8 ------------------dvvfghijklmnopqvrstuv
> int16 ------------------dwwfghijklmnopqwrstuw
> int32 ------------------dxxfghijklmnopqxrstux
> int64 ------------------dyyfghijklmnopqyrstuy
> uint8 ------------------dzzfghijklmnopqzrstuz
> uint16 ------------------dAAfghijklmnopqArstuA
> uint32 ------------------dBBfghijklmnopqBrstuB
> uint64 ------------------dCCfghijklmnopqCrstuC
> fp8e4nv ------------------dDDfghijklmnopqDrstuD
> fp8e5 ------------------dEEfghijklmnopqErstuE
> fp16 ------------------dFFfghijklmnopqFrstuF
> bf16 ------------------dGGfghijklmnopqGrstuG
> fp32 ------------------dHHfghijklmnopqHrstuH
> fp64 ------------------dIIfghijklmnopqIrstuI
> *int32 b--------------JK-dLLfghijklmnopqLrstuL
> *fp32 c--------------MN-dOOfghijklmnopqOrstuO
> &fp32 ------------------dPPfghijklmnopqPrstuP
> bool:1 ddddddddddddddddddddddddddddddddddddddd
> bool:0 evwxyzABCDEFGHILOPdQRfghijklmnopqSrstuT
> int:0 evwxyzABCDEFGHILOPdQRfghijklmnopqSrstuT
> int:1 fffffffffffffffffffffffffffffffffffffff
> int:-1 ggggggggggggggggggggggggggggggggggggggg
> int:100 hhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhhh
> int:200 iiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiiii
> int:-200 jjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjjj
> int:40000 kkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkkk
> int:70000 lllllllllllllllllllllllllllllllllllllll
> int:3000000000 mmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmmm
> int:-3000000000 nnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnnn
> int:1099511627776 ooooooooooooooooooooooooooooooooooooooo
> int:9223372036854775808 ppppppppppppppppppppppppppppppppppppppp
> int:18446744073709551616 qqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqqq
> float:0000000000000000 evwxyzABCDEFGHILOPdQRfghijklmnopqSrstuT
> float:3fe0000000000000 rrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrrr
> float:bfe0000000000000 sssssssssssssssssssssssssssssssssssssss
> float:37a16c262777579c ttttttttttttttttttttttttttttttttttttttt
> float:7e37e43c8800759c uuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuuu
> none evwxyzABCDEFGHILOPdQRfghijklmnopqSrstuT
# pow
| bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c int:3 int32 fp32
= aa K int:1
= ab K float:3ff0000000000000
= ac K int:0
= ad K float:0000000000000000
= ae K int:-1
= af K float:bff0000000000000
= ag K complex
= ah K int:100
= ai K float:3f847ae147ae147b
= aj K long:665:0
= ak K long:1329:0
= al K long:265755:0
= am K long:465070:0
= an K float:4024000000000000
= ao K float:3fb999999999999a
= ap K int:1000000
= aq K int:200
= ar K float:3f747ae147ae147b
= as K long:765:0
= at K long:1529:0
= au K long:305755:0
= av K long:535070:0
= aw K float:402c48c6001f0ac0
= ax K float:3fb21a1851ff630a
= ay K int:8000000
= az K int:-200
= aA K float:bf747ae147ae147b
= aB K int:-8000000
= aC K int:40000
= aD K float:3efa36e2eb1c432d
= aE K long:3058:0
= aF K long:611509:0
= aG K long:1070140:0
= aH K float:4069000000000000
= aI K int:64000000000000
= aJ K int:70000
= aK K float:3eedf5959efbba7c
= aL K long:1610:0
= aM K long:3220:0
= aN K long:643803:0
= aO K long:1126655:0
= aP K float:40708933bcacd277
= aQ K float:3f6ef67d503328d5
= aR K int:343000000000000
= aS K int:3000000000
= aT K float:3df6e80fe033c8c6
= aU K long:3149:0
= aV K long:6297:0
= aW K long:1259293:0
= aX K long:2203763:0
= aY K float:40eabe882f1bb519
= aZ K float:3ef324f040696c36
= a0 K int:27000000000000000000000000000
= a1 K int:-3000000000
= a2 K float:bdf6e80fe033c8c6
= a3 K int:-27000000000000000000000000000
= a4 K int:1099511627776
= a5 K float:3d70000000000000
= a6 K long:4001:0
= a7 K long:8001:0
= a8 K long:1600001:0
= a9 K long:2800001:0
= ba K float:4130000000000000
= bb K float:3eb0000000000000
= bc K int:1329227995784915872903807060280344576
= bd K int:9223372036854775808
= be K float:3c00000000000000
= bf K long:6301:0
= bg K long:12601:0
= bh K long:2520001:0
= bi K long:4410001:0
= bj K float:41e6a09e667f3bcd
= bk K float:3df6a09e667f3bcd
= bl K int:784637716923335095479473677900958302012794430558004314112
= bm K int:18446744073709551616
= bn K float:3bf0000000000000
= bo K long:6401:0
= bp K long:12801:0
= bq K long:2560001:0
= br K long:4480001:0
= bs K float:41f0000000000000
= bt K float:3df0000000000000
= bu K int:6277101735386680763835789423207666416102355444464034512896
= bv K float:3fe0000000000000
= bw K float:4000000000000000
= bx K float:39b0000000000000
= by K float:3370000000000000
= bz K float:4c70000000000000
= bA K float:3fe6a09e667f3bcd
= bB K float:3ff6a09e667f3bcd
= bC K float:3fc0000000000000
= bD K float:bfe0000000000000
= bE K float:c000000000000000
= bF K float:bfc0000000000000
= bG K float:37a16c262777579c
= bH K float:483d6329f1c35ca5
= bI K float:3bc79ca10c924223
= bJ K float:4415af1d78b58c40
= bK K float:2704a8729fc3ddb6
= bL K float:7e37e43c8800759c
= bM K float:01a56e1fc2f8f359
= bN K float:5f138d352e5096af
= bO K float:20ca2fe76a3f9475
= bP K int:3
= bQ K float:3fd5555555555555
= bR K int:515377520732011331036461129765621272702107522001
= bS K long:317:5bfaff1eaaf8b0a1
= bT K float:2c20155938366474
= bU K long:63399:988ee974c1e36d01
= bV K long:110948:912ac89d836ce6c1
= bW K float:3ffbb67ae8584caa
= bX K float:3fe279a74590331c
= bY K int:27
> bool:1 aaaaaaaaabaaaaabaaaaaaabaaaaaaabababababaa----
> bool:0 acaaaaac--acac--acacac--acacacabad--adadac----
> int:0 acaaaaac--acac--acacac--acacacabad--adadac----
> int:1 aaaaaaaaabaaaaabaaaaaaabaaaaaaabababababaa----
> int:-1 aeaaaaaeafaaaaabaaaaaaabaaaaaaabagagagabae----
> int:100 ahaaaaahaiajakadalam~~ad~~~~~~abanaoab--ap----
> int:200 aqaaaaaqarasatadauav~~ad~~~~~~abawaxab--ay----
> int:-200 azaaaaazaAasatadauav~~ad~~~~~~abagagag--aB----
> int:40000 aCaaaaaCaDataEadaFaG~~ad~~~~~~abaHarab--aI----
> int:70000 aJaaaaaJaKaLaMadaNaO~~ad~~~~~~abaPaQab--aR----
> int:3000000000 aSaaaaaSaTaUaVadaWaX~~ad~~~~~~abaYaZab--a0----
> int:-3000000000 a1aaaaa1a2aUaVadaWaX~~ad~~~~~~abagagag--a3----
> int:1099511627776 a4aaaaa4a5a6a7ada8a9~~ad~~~~~~abbabbab--bc----
> int:9223372036854775808 bdaaaabdbebfbgadbhbi~~ad~~~~~~abbjbkab--bl----
> int:18446744073709551616 bmaaaabmbnbobpadbqbr~~ad~~~~~~abbsbtab--bu----
> float:0000000000000000 adababad--adad--adadad--adadadabad--adadad----
> float:3fe0000000000000 bvababbvbwbxbybzadadad--adadadabbAbBabadbC----
> float:bfe0000000000000 bDababbDbEbxbybzadadad--adadadabagagagadbF----
> float:37a16c262777579c bGababbGbHadad--adadad--adadadabbIbJabadbK----
> float:7e37e43c8800759c bLababbLbM----ad------ad------abbNbOab--------
> int:3 bPaaaabPbQbRbSbTbUbV~~ad~~~~~~abbWbXab--bY----
> int32 ----------------------------------------------
> fp32 ----------------------------------------------
# objects
| str:,str: str:,str:ab str:,str:b str:,dtype str:,dtype:int32 str:,(int:1,int:2) str:,() str:,(int32,fp32) str:,bool:1 str:,int:2 str:,float:3fe0000000000000 str:,none str:,int32 str:,*fp32 str:ab,str: str:ab,str:ab str:ab,str:b str:ab,dtype str:ab,dtype:int32 str:ab,(int:1,int:2) str:ab,() str:ab,(int32,fp32) str:ab,bool:1 str:ab,int:2 str:ab,float:3fe0000000000000 str:ab,none str:ab,int32 str:ab,*fp32 str:b,str: str:b,str:ab str:b,str:b str:b,dtype str:b,dtype:int32 str:b,(int:1,int:2) str:b,() str:b,(int32,fp32) str:b,bool:1 str:b,int:2 str:b,float:3fe0000000000000 str:b,none str:b,int32 str:b,*fp32 dtype,str: dtype,str:ab dtype,str:b dtype,dtype dtype,dtype:int32 dtype,(int:1,int:2) dtype,() dtype,(int32,fp32) dtype,bool:1 dtype,int:2 dtype,float:3fe0000000000000 dtype,none dtype,int32 dtype,*fp32 dtype:int32,str: dtype:int32,str:ab dtype:int32,str:b dtype:int32,dtype dtype:int32,dtype:int32 dtype:int32,(int:1,int:2) dtype:int32,() dtype:int32,(int32,fp32) dtype:int32,bool:1 dtype:int32,int:2 dtype:int32,float:3fe0000000000000 dtype:int32,none dtype:int32,int32 dtype:int32,*fp32 (int:1,int:2),str: (int:1,int:2),str:ab (int:1,int:2),str:b (int:1,int:2),dtype (int:1,int:2),dtype:int32 (int:1,int:2),(int:1,int:2) (int:1,int:2),() (int:1,int:2),(int32,fp32) (int:1,int:2),bool:1 (int:1,int:2),int:2 (int:1,int:2),float:3fe0000000000000 (int:1,int:2),none (int:1,int:2),int32 (int:1,int:2),*fp32 (),str: (),str:ab (),str:b (),dtype (),dtype:int32 (),(int:1,int:2) (),() (),(int32,fp32) (),bool:1 (),int:2 (),float:3fe0000000000000 (),none (),int32 (),*fp32 (int32,fp32),str: (int32,fp32),str:ab (int32,fp32),str:b (int32,fp32),dtype (int32,fp32),dtype:int32 (int32,fp32),(int:1,int:2) (int32,fp32),() (int32,fp32),(int32,fp32) (int32,fp32),bool:1 (int32,fp32),int:2 (int32,fp32),float:3fe0000000000000 (int32,fp32),none (int32,fp32),int32 (int32,fp32),*fp32 bool:1,str: bool:1,str:ab bool:1,str:b bool:1,dtype bool:1,dtype:int32 bool:1,(int:1,int:2) bool:1,() bool:1,(int32,fp32) int:2,str: int:2,str:ab int:2,str:b int:2,dtype int:2,dtype:int32 int:2,(int:1,int:2) int:2,() int:2,(int32,fp32) float:3fe0000000000000,str: float:3fe0000000000000,str:ab float:3fe0000000000000,str:b float:3fe0000000000000,dtype float:3fe0000000000000,dtype:int32 float:3fe0000000000000,(int:1,int:2) float:3fe0000000000000,() float:3fe0000000000000,(int32,fp32) none,str: none,str:ab none,str:b none,dtype none,dtype:int32 none,(int:1,int:2) none,() none,(int32,fp32) int32,str: int32,str:ab int32,str:b int32,dtype int32,dtype:int32 int32,(int:1,int:2) int32,() int32,(int32,fp32) *fp32,str: *fp32,str:ab *fp32,str:b *fp32,dtype *fp32,dtype:int32 *fp32,(int:1,int:2) *fp32,() *fp32,(int32,fp32)
= a K str:
= b K str:ab
= c K str:b
= d K str:abab
= e K str:abb
= f K str:bab
= g K str:bb
= h (K int:1, K int:2, K int:1, K int:2)
= i (K int:1, K int:2)
= j (K int:1, K int:2, int32, fp32)
= k ()
= l (int32, fp32)
= m (int32, fp32, K int:1, K int:2)
= n (int32, fp32, int32, fp32)
= o K bool:0
= p K bool:1
> add abc-----------bde-----------cfg--------------------------------------------hij-----------ikl-----------mln------------------------------------------------------
> sub ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> mul --------aa------------bd------------cg----------------------------------------ih------------kk------------ln----abc-----adg-------------------------------------
> truediv ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> floordiv ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> mod -----aaa-----------bbb-----------ccc----------------------------------------------------------------------------------------------------------------------------
> and ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> or ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> xor ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> shl ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> shr ----------------------------------------------------------------------------------------------------------------------------------------------------------------
> lt opp-----------oop-----------ooo---------------------------------------------------------------------------------------------------------------------------------
> le ppp-----------opp-----------oop---------------------------------------------------------------------------------------------------------------------------------
> gt ooo-----------poo-----------ppo---------------------------------------------------------------------------------------------------------------------------------
> ge poo-----------ppo-----------ppp---------------------------------------------------------------------------------------------------------------------------------
> eq poooo---oooo--opooo---oooo--oopoo---oooo--ooopoooooooo--oooopooooooo-------po------------opo------------o-------ooooo---ooooo---ooooo---ooooo-------------------
> ne opppp---pppp--poppp---pppp--ppopp---pppp--pppopppppppp--ppppoppppppp-------op------------pop------------p-------ppppp---ppppp---ppppp---ppppp-------------------
> pow ----------------------------------------------------------------------------------------------------------------------------------------------------------------
# offset
| p+k k+p p-k k-p
= a *fp32 | extui i1 i64;addptr *f32
= b *fp32 | subi i1;extui i1 i64;addptr *f32
= c *fp32 | addptr *f32
= d *fp32 | subi i8;addptr *f32
= e *fp32 | subi i16;addptr *f32
= f *fp32 | subi i32;addptr *f32
= g *fp32 | subi i64;addptr *f32
= h *fp32 | extui i8 i64;addptr *f32
= i *fp32 | subi i8;extui i8 i64;addptr *f32
= j *fp32 | extui i16 i64;addptr *f32
= k *fp32 | subi i16;extui i16 i64;addptr *f32
= l *fp32 | extui i32 i64;addptr *f32
= m *fp32 | subi i32;extui i32 i64;addptr *f32
> int1 aab-
> int8 ccd-
> int16 cce-
> int32 ccf-
> int64 ccg-
> uint8 hhi-
> uint16 jjk-
> uint32 llm-
> uint64 ccg-
> fp8e4nv ----
> fp8e5 ----
> fp16 ----
> bf16 ----
> fp32 ----
> fp64 ----
> *int32 ----
> *fp32 ----
> &fp32 ----
> bool:1 aab-
> bool:0 aab-
> int:0 ccf-
> int:1 ccf-
> int:-1 ccf-
> int:100 ccf-
> int:200 ccf-
> int:-200 ccf-
> int:40000 ccf-
> int:70000 ccf-
> int:3000000000 llm-
> int:-3000000000 ccg-
> int:1099511627776 ccg-
> int:9223372036854775808 ccg-
> int:18446744073709551616 ----
> float:0000000000000000 ----
> float:3fe0000000000000 ----
> float:bfe0000000000000 ----
> float:37a16c262777579c ----
> float:7e37e43c8800759c ----
> none ----
# clamp
| int1,int1 int1,int8 int1,int32 int1,uint32 int1,int64 int1,fp8e5 int1,fp16 int1,bf16 int1,fp32 int1,fp64 int1,int:1 int1,int:200 int1,int:-1 int1,float:3fe0000000000000 int1,float:37a16c262777579c int8,int1 int8,int8 int8,int32 int8,uint32 int8,int64 int8,fp8e5 int8,fp16 int8,bf16 int8,fp32 int8,fp64 int8,int:1 int8,int:200 int8,int:-1 int8,float:3fe0000000000000 int8,float:37a16c262777579c int32,int1 int32,int8 int32,int32 int32,uint32 int32,int64 int32,fp8e5 int32,fp16 int32,bf16 int32,fp32 int32,fp64 int32,int:1 int32,int:200 int32,int:-1 int32,float:3fe0000000000000 int32,float:37a16c262777579c uint32,int1 uint32,int8 uint32,int32 uint32,uint32 uint32,int64 uint32,fp8e5 uint32,fp16 uint32,bf16 uint32,fp32 uint32,fp64 uint32,int:1 uint32,int:200 uint32,int:-1 uint32,float:3fe0000000000000 uint32,float:37a16c262777579c int64,int1 int64,int8 int64,int32 int64,uint32 int64,int64 int64,fp8e5 int64,fp16 int64,bf16 int64,fp32 int64,fp64 int64,int:1 int64,int:200 int64,int:-1 int64,float:3fe0000000000000 int64,float:37a16c262777579c fp8e5,int1 fp8e5,int8 fp8e5,int32 fp8e5,uint32 fp8e5,int64 fp8e5,fp8e5 fp8e5,fp16 fp8e5,bf16 fp8e5,fp32 fp8e5,fp64 fp8e5,int:1 fp8e5,int:200 fp8e5,int:-1 fp8e5,float:3fe0000000000000 fp8e5,float:37a16c262777579c fp16,int1 fp16,int8 fp16,int32 fp16,uint32 fp16,int64 fp16,fp8e5 fp16,fp16 fp16,bf16 fp16,fp32 fp16,fp64 fp16,int:1 fp16,int:200 fp16,int:-1 fp16,float:3fe0000000000000 fp16,float:37a16c262777579c bf16,int1 bf16,int8 bf16,int32 bf16,uint32 bf16,int64 bf16,fp8e5 bf16,fp16 bf16,bf16 bf16,fp32 bf16,fp64 bf16,int:1 bf16,int:200 bf16,int:-1 bf16,float:3fe0000000000000 bf16,float:37a16c262777579c fp32,int1 fp32,int8 fp32,int32 fp32,uint32 fp32,int64 fp32,fp8e5 fp32,fp16 fp32,bf16 fp32,fp32 fp32,fp64 fp32,int:1 fp32,int:200 fp32,int:-1 fp32,float:3fe0000000000000 fp32,float:37a16c262777579c fp64,int1 fp64,int8 fp64,int32 fp64,uint32 fp64,int64 fp64,fp8e5 fp64,fp16 fp64,bf16 fp64,fp32 fp64,fp64 fp64,int:1 fp64,int:200 fp64,int:-1 fp64,float:3fe0000000000000 fp64,float:37a16c262777579c int:1,int1 int:1,int8 int:1,int32 int:1,uint32 int:1,int64 int:1,fp8e5 int:1,fp16 int:1,bf16 int:1,fp32 int:1,fp64 int:1,int:1 int:1,int:200 int:1,int:-1 int:1,float:3fe0000000000000 int:1,float:37a16c262777579c int:200,int1 int:200,int8 int:200,int32 int:200,uint32 int:200,int64 int:200,fp8e5 int:200,fp16 int:200,bf16 int:200,fp32 int:200,fp64 int:200,int:1 int:200,int:200 int:200,int:-1 int:200,float:3fe0000000000000 int:200,float:37a16c262777579c int:-1,int1 int:-1,int8 int:-1,int32 int:-1,uint32 int:-1,int64 int:-1,fp8e5 int:-1,fp16 int:-1,bf16 int:-1,fp32 int:-1,fp64 int:-1,int:1 int:-1,int:200 int:-1,int:-1 int:-1,float:3fe0000000000000 int:-1,float:37a16c262777579c float:3fe0000000000000,int1 float:3fe0000000000000,int8 float:3fe0000000000000,int32 float:3fe0000000000000,uint32 float:3fe0000000000000,int64 float:3fe0000000000000,fp8e5 float:3fe0000000000000,fp16 float:3fe0000000000000,bf16 float:3fe0000000000000,fp32 float:3fe0000000000000,fp64 float:3fe0000000000000,int:1 float:3fe0000000000000,int:200 float:3fe0000000000000,int:-1 float:3fe0000000000000,float:3fe0000000000000 float:3fe0000000000000,float:37a16c262777579c float:37a16c262777579c,int1 float:37a16c262777579c,int8 float:37a16c262777579c,int32 float:37a16c262777579c,uint32 float:37a16c262777579c,int64 float:37a16c262777579c,fp8e5 float:37a16c262777579c,fp16 float:37a16c262777579c,bf16 float:37a16c262777579c,fp32 float:37a16c262777579c,fp64 float:37a16c262777579c,int:1 float:37a16c262777579c,int:200 float:37a16c262777579c,int:-1 float:37a16c262777579c,float:3fe0000000000000 float:37a16c262777579c,float:37a16c262777579c
= a fp16 | clampf f16
= b fp32 | clampf f32
= c fp64 | clampf f64
> int1 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int8 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int16 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int32 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int64 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint8 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint16 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint32 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint64 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> fp8e4nv ------abb!---b!------abb!---b!------abb!---b!------abb!---b!------abb!---b!-----aabb!---b!aaaaaaabb!aaab!bbbbbbbbb!bbbb!bbbbbbbbb!bbbb!!!!!!!!!!!!!!!!------abb!---b!------abb!---b!------abb!---b!bbbbbbbbb!bbbb!!!!!!!!!!!!!!!!
> fp8e5 ------abb!---b!------abb!---b!------abb!---b!------abb!---b!------abb!---b!-----!abb!---b!aaaaaaabb!aaab!bbbbbbbbb!bbbb!bbbbbbbbb!bbbb!!!!!!!!!!!!!!!!------abb!---b!------abb!---b!------abb!---b!bbbbbbbbb!bbbb!!!!!!!!!!!!!!!!
> fp16 aaaaa-abbcaaabcaaaaa-abbcaaabcaaaaa-abbcaaabcaaaaa-abbcaaabcaaaaa-abbcaaabc-----aabb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!cccccccccaaaaa-abbcaaabcaaaaa-abbcaaabcaaaaa-abbcaaabcbbbbbbbbbcbbbbcccccc!ccccccccc
> bf16 bbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbc-----bbbb!---b!bbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!cccccccccbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc
> fp32 bbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbc-----bbbb!---b!bbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!cccccccccbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc
> fp64 ccccc-cccccccccccccc-cccccccccccccc-cccccccccccccc-cccccccccccccc-ccccccccc-----!ccc!---c!cccccccccccccccccccccccccccccccccccccccccccccccccc!cccccccccccccc-cccccccccccccc-cccccccccccccc-ccccccccccccccccccccccccccccc!ccccccccc
> int:1 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abb!---b!aaaaaaabbcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> float:3fe0000000000000 bbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbc-----bbbb!---b!bbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!cccccccccbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbb-bbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc
# fma
| int1,int1 int1,int8 int1,int32 int1,uint32 int1,int64 int1,fp8e5 int1,fp16 int1,bf16 int1,fp32 int1,fp64 int1,int:1 int1,int:200 int1,int:-1 int1,float:3fe0000000000000 int1,float:37a16c262777579c int8,int1 int8,int8 int8,int32 int8,uint32 int8,int64 int8,fp8e5 int8,fp16 int8,bf16 int8,fp32 int8,fp64 int8,int:1 int8,int:200 int8,int:-1 int8,float:3fe0000000000000 int8,float:37a16c262777579c int32,int1 int32,int8 int32,int32 int32,uint32 int32,int64 int32,fp8e5 int32,fp16 int32,bf16 int32,fp32 int32,fp64 int32,int:1 int32,int:200 int32,int:-1 int32,float:3fe0000000000000 int32,float:37a16c262777579c uint32,int1 uint32,int8 uint32,int32 uint32,uint32 uint32,int64 uint32,fp8e5 uint32,fp16 uint32,bf16 uint32,fp32 uint32,fp64 uint32,int:1 uint32,int:200 uint32,int:-1 uint32,float:3fe0000000000000 uint32,float:37a16c262777579c int64,int1 int64,int8 int64,int32 int64,uint32 int64,int64 int64,fp8e5 int64,fp16 int64,bf16 int64,fp32 int64,fp64 int64,int:1 int64,int:200 int64,int:-1 int64,float:3fe0000000000000 int64,float:37a16c262777579c fp8e5,int1 fp8e5,int8 fp8e5,int32 fp8e5,uint32 fp8e5,int64 fp8e5,fp8e5 fp8e5,fp16 fp8e5,bf16 fp8e5,fp32 fp8e5,fp64 fp8e5,int:1 fp8e5,int:200 fp8e5,int:-1 fp8e5,float:3fe0000000000000 fp8e5,float:37a16c262777579c fp16,int1 fp16,int8 fp16,int32 fp16,uint32 fp16,int64 fp16,fp8e5 fp16,fp16 fp16,bf16 fp16,fp32 fp16,fp64 fp16,int:1 fp16,int:200 fp16,int:-1 fp16,float:3fe0000000000000 fp16,float:37a16c262777579c bf16,int1 bf16,int8 bf16,int32 bf16,uint32 bf16,int64 bf16,fp8e5 bf16,fp16 bf16,bf16 bf16,fp32 bf16,fp64 bf16,int:1 bf16,int:200 bf16,int:-1 bf16,float:3fe0000000000000 bf16,float:37a16c262777579c fp32,int1 fp32,int8 fp32,int32 fp32,uint32 fp32,int64 fp32,fp8e5 fp32,fp16 fp32,bf16 fp32,fp32 fp32,fp64 fp32,int:1 fp32,int:200 fp32,int:-1 fp32,float:3fe0000000000000 fp32,float:37a16c262777579c fp64,int1 fp64,int8 fp64,int32 fp64,uint32 fp64,int64 fp64,fp8e5 fp64,fp16 fp64,bf16 fp64,fp32 fp64,fp64 fp64,int:1 fp64,int:200 fp64,int:-1 fp64,float:3fe0000000000000 fp64,float:37a16c262777579c int:1,int1 int:1,int8 int:1,int32 int:1,uint32 int:1,int64 int:1,fp8e5 int:1,fp16 int:1,bf16 int:1,fp32 int:1,fp64 int:1,int:1 int:1,int:200 int:1,int:-1 int:1,float:3fe0000000000000 int:1,float:37a16c262777579c int:200,int1 int:200,int8 int:200,int32 int:200,uint32 int:200,int64 int:200,fp8e5 int:200,fp16 int:200,bf16 int:200,fp32 int:200,fp64 int:200,int:1 int:200,int:200 int:200,int:-1 int:200,float:3fe0000000000000 int:200,float:37a16c262777579c int:-1,int1 int:-1,int8 int:-1,int32 int:-1,uint32 int:-1,int64 int:-1,fp8e5 int:-1,fp16 int:-1,bf16 int:-1,fp32 int:-1,fp64 int:-1,int:1 int:-1,int:200 int:-1,int:-1 int:-1,float:3fe0000000000000 int:-1,float:37a16c262777579c float:3fe0000000000000,int1 float:3fe0000000000000,int8 float:3fe0000000000000,int32 float:3fe0000000000000,uint32 float:3fe0000000000000,int64 float:3fe0000000000000,fp8e5 float:3fe0000000000000,fp16 float:3fe0000000000000,bf16 float:3fe0000000000000,fp32 float:3fe0000000000000,fp64 float:3fe0000000000000,int:1 float:3fe0000000000000,int:200 float:3fe0000000000000,int:-1 float:3fe0000000000000,float:3fe0000000000000 float:3fe0000000000000,float:37a16c262777579c float:37a16c262777579c,int1 float:37a16c262777579c,int8 float:37a16c262777579c,int32 float:37a16c262777579c,uint32 float:37a16c262777579c,int64 float:37a16c262777579c,fp8e5 float:37a16c262777579c,fp16 float:37a16c262777579c,bf16 float:37a16c262777579c,fp32 float:37a16c262777579c,fp64 float:37a16c262777579c,int:1 float:37a16c262777579c,int:200 float:37a16c262777579c,int:-1 float:37a16c262777579c,float:3fe0000000000000 float:37a16c262777579c,float:37a16c262777579c
= a fp16 | fma f16
= b fp32 | fma f32
= c fp64 | fma f64
= d bf16 | fma bf16
> int1 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int8 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int16 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int32 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> int64 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint8 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint16 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint32 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> uint64 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> fp8e4nv ---------------------------------------------------------------------------aaaaaaaabcaaabcaaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbc!!!!!!!!!!!!!!!---------------------------------------------bbbbbbbbbcbbbbc!!!!!!!!!!!!!!!
> fp8e5 --------------------------------------------------------------------------------!abb!---b!aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbc!!!!!!!!!!!!!!!---------------------------------------------bbbbbbbbbcbbbbc!!!!!!!!!!!!!!!
> fp16 aaaaaaaabcaaabcaaaaaaaabcaaabcaaaaaaaabcaaabcaaaaaaaabcaaabcaaaaaaaabcaaabcaaaaaaaabcaaabcaaaaaaaabcaaabcaaaaaaaabcaaabcbbbbbbbbbcbbbbcccccc!cccccccccaaaaaaaabcaaabcaaaaaaaabcaaabcaaaaaaaabcaaabcbbbbbbbbbcbbbbcccccc!ccccccccc
> bf16 bbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcaaaaaaaabcaaabcbbbbbbadbcbbbbcbbbbbbbbbcbbbbcccccc!cccccccccbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc
> fp32 bbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!cccccccccbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc
> fp64 ccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!ccccccccc!!!!!!!!!!!!!!!ccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!cccccccccccccc!ccccccccc
> int:1 ------abbc---bc------abbc---bc------abbc---bc------abbc---bc------abbc---bc---------------aaaaaaaabcaaabcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc------abbc---bc------abbc---bc------abbc---bcbbbbbbbbbcbbbbcccccc!ccccccccc
> float:3fe0000000000000 bbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!cccccccccbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcbbbbbbbbbcbbbbcccccc!ccccccccc
# text
| value
= a True
= b False
= c 0
= d 1
= e -1
= f 100
= g 200
= h -200
= i 40000
= j 70000
= k 3000000000
= l -3000000000
= m 1099511627776
= n 9223372036854775808
= o 18446744073709551616
= p 0.0
= q 0.5
= r -0.5
= s 1e-40
= t 1e+300
= u -0.0
= v 2147483647
= w 2147483648
= x 4294967295
= y 4294967296
= z 9223372036854775807
= A 18446744073709551615
= B -2147483648
= C -2147483649
= D -9223372036854775808
= E -9223372036854775809
= F 1.1754943508222875e-38
= G 1.1754943508222874e-38
= H 3.4028234663852886e+38
= I 3.402823466385289e+38
= J inf
= K -inf
= L nan
= M 2.0
= N 5e-324
> bool:1 a
> bool:0 b
> int:0 c
> int:1 d
> int:-1 e
> int:100 f
> int:200 g
> int:-200 h
> int:40000 i
> int:70000 j
> int:3000000000 k
> int:-3000000000 l
> int:1099511627776 m
> int:9223372036854775808 n
> int:18446744073709551616 o
> float:0000000000000000 p
> float:3fe0000000000000 q
> float:bfe0000000000000 r
> float:37a16c262777579c s
> float:7e37e43c8800759c t
> float:8000000000000000 u
> int:2147483647 v
> int:2147483648 w
> int:4294967295 x
> int:4294967296 y
> int:9223372036854775807 z
> int:18446744073709551615 A
> int:-2147483648 B
> int:-2147483649 C
> int:-9223372036854775808 D
> int:-9223372036854775809 E
> float:3810000000000000 F
> float:380fffffffffffff G
> float:47efffffe0000000 H
> float:47efffffe0000001 I
> float:7ff0000000000000 J
> float:fff0000000000000 K
> float:7ff8000000000000 L
> float:4000000000000000 M
> float:0000000000000001 N
# neg
| value
= a int1 | subi i1
= b int8 | subi i8
= c int16 | subi i16
= d int32 | subi i32
= e int64 | subi i64
= f uint8 | subi i8
= g uint16 | subi i16
= h uint32 | subi i32
= i uint64 | subi i64
= j fp16 | subf f16
= k bf16 | subf bf16
= l fp32 | subf f32
= m fp64 | subf f64
= n K int:-1
= o K int:0
= p K int:1
= q K int:-100
= r K int:-200
= s K int:200
= t K int:-40000
= u K int:-70000
= v K int:-3000000000
= w K int:3000000000
= x K int:-1099511627776
= y K int:-9223372036854775808
= z K int:-18446744073709551616
= A K float:8000000000000000
= B K float:bfe0000000000000
= C K float:3fe0000000000000
= D K float:b7a16c262777579c
= E K float:fe37e43c8800759c
= F K float:0000000000000000
= G K int:-2147483647
= H K int:-2147483648
= I K int:-4294967295
= J K int:-4294967296
= K K int:-9223372036854775807
= L K int:-18446744073709551615
= M K int:2147483648
= N K int:2147483649
= O K int:9223372036854775808
= P K int:9223372036854775809
= Q K float:b810000000000000
= R K float:b80fffffffffffff
= S K float:c7efffffe0000000
= T K float:c7efffffe0000001
= U K float:fff0000000000000
= V K float:7ff0000000000000
= W K float:7ff8000000000000
= X K float:c000000000000000
= Y K float:8000000000000001
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 f
> uint16 g
> uint32 h
> uint64 i
> fp8e4nv !
> fp8e5 !
> fp16 j
> bf16 k
> fp32 l
> fp64 m
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 n
> bool:0 o
> int:0 o
> int:1 n
> int:-1 p
> int:100 q
> int:200 r
> int:-200 s
> int:40000 t
> int:70000 u
> int:3000000000 v
> int:-3000000000 w
> int:1099511627776 x
> int:9223372036854775808 y
> int:18446744073709551616 z
> float:0000000000000000 A
> float:3fe0000000000000 B
> float:bfe0000000000000 C
> float:37a16c262777579c D
> float:7e37e43c8800759c E
> none -
> float:8000000000000000 F
> int:2147483647 G
> int:2147483648 H
> int:4294967295 I
> int:4294967296 J
> int:9223372036854775807 K
> int:18446744073709551615 L
> int:-2147483648 M
> int:-2147483649 N
> int:-9223372036854775808 O
> int:-9223372036854775809 P
> float:3810000000000000 Q
> float:380fffffffffffff R
> float:47efffffe0000000 S
> float:47efffffe0000001 T
> float:7ff0000000000000 U
> float:fff0000000000000 V
> float:7ff8000000000000 W
> float:4000000000000000 X
> float:0000000000000001 Y
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# pos
| value
= a K int:1
= b K int:0
= c K int:-1
= d K int:100
= e K int:200
= f K int:-200
= g K int:40000
= h K int:70000
= i K int:3000000000
= j K int:-3000000000
= k K int:1099511627776
= l K int:9223372036854775808
= m K int:18446744073709551616
= n K float:0000000000000000
= o K float:3fe0000000000000
= p K float:bfe0000000000000
= q K float:37a16c262777579c
= r K float:7e37e43c8800759c
= s K float:8000000000000000
= t K int:2147483647
= u K int:2147483648
= v K int:4294967295
= w K int:4294967296
= x K int:9223372036854775807
= y K int:18446744073709551615
= z K int:-2147483648
= A K int:-2147483649
= B K int:-9223372036854775808
= C K int:-9223372036854775809
= D K float:3810000000000000
= E K float:380fffffffffffff
= F K float:47efffffe0000000
= G K float:47efffffe0000001
= H K float:7ff0000000000000
= I K float:fff0000000000000
= J K float:7ff8000000000000
= K K float:4000000000000000
= L K float:0000000000000001
> int1 -
> int8 -
> int16 -
> int32 -
> int64 -
> uint8 -
> uint16 -
> uint32 -
> uint64 -
> fp8e4nv -
> fp8e5 -
> fp16 -
> bf16 -
> fp32 -
> fp64 -
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 a
> bool:0 b
> int:0 b
> int:1 a
> int:-1 c
> int:100 d
> int:200 e
> int:-200 f
> int:40000 g
> int:70000 h
> int:3000000000 i
> int:-3000000000 j
> int:1099511627776 k
> int:9223372036854775808 l
> int:18446744073709551616 m
> float:0000000000000000 n
> float:3fe0000000000000 o
> float:bfe0000000000000 p
> float:37a16c262777579c q
> float:7e37e43c8800759c r
> none -
> float:8000000000000000 s
> int:2147483647 t
> int:2147483648 u
> int:4294967295 v
> int:4294967296 w
> int:9223372036854775807 x
> int:18446744073709551615 y
> int:-2147483648 z
> int:-2147483649 A
> int:-9223372036854775808 B
> int:-9223372036854775809 C
> float:3810000000000000 D
> float:380fffffffffffff E
> float:47efffffe0000000 F
> float:47efffffe0000001 G
> float:7ff0000000000000 H
> float:fff0000000000000 I
> float:7ff8000000000000 J
> float:4000000000000000 K
> float:0000000000000001 L
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# invert
| value
= a int1 | xori i1
= b int8 | xori i8
= c int16 | xori i16
= d int32 | xori i32
= e int64 | xori i64
= f uint8 | xori i8
= g uint16 | xori i16
= h uint32 | xori i32
= i uint64 | xori i64
= j K int:-2
= k K int:-1
= l K int:0
= m K int:-101
= n K int:-201
= o K int:199
= p K int:-40001
= q K int:-70001
= r K int:-3000000001
= s K int:2999999999
= t K int:-1099511627777
= u K int:-9223372036854775809
= v K int:-18446744073709551617
= w K int:-2147483648
= x K int:-2147483649
= y K int:-4294967296
= z K int:-4294967297
= A K int:-9223372036854775808
= B K int:-18446744073709551616
= C K int:2147483647
= D K int:2147483648
= E K int:9223372036854775807
= F K int:9223372036854775808
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 f
> uint16 g
> uint32 h
> uint64 i
> fp8e4nv -
> fp8e5 -
> fp16 -
> bf16 -
> fp32 -
> fp64 -
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 j
> bool:0 k
> int:0 k
> int:1 j
> int:-1 l
> int:100 m
> int:200 n
> int:-200 o
> int:40000 p
> int:70000 q
> int:3000000000 r
> int:-3000000000 s
> int:1099511627776 t
> int:9223372036854775808 u
> int:18446744073709551616 v
> float:0000000000000000 -
> float:3fe0000000000000 -
> float:bfe0000000000000 -
> float:37a16c262777579c -
> float:7e37e43c8800759c -
> none -
> float:8000000000000000 -
> int:2147483647 w
> int:2147483648 x
> int:4294967295 y
> int:4294967296 z
> int:9223372036854775807 A
> int:18446744073709551615 B
> int:-2147483648 C
> int:-2147483649 D
> int:-9223372036854775808 E
> int:-9223372036854775809 F
> float:3810000000000000 -
> float:380fffffffffffff -
> float:47efffffe0000000 -
> float:47efffffe0000001 -
> float:7ff0000000000000 -
> float:fff0000000000000 -
> float:7ff8000000000000 -
> float:4000000000000000 -
> float:0000000000000001 -
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# not
| value
= a int1 | xori i1
= b int1 | ptr_to_int *i32 i64;cmpi.ne i64;xori i1
= c int1 | ptr_to_int *f32 i64;cmpi.ne i64;xori i1
= d K bool:0
= e K bool:1
> int1 a
> int8 -
> int16 -
> int32 -
> int64 -
> uint8 -
> uint16 -
> uint32 -
> uint64 -
> fp8e4nv -
> fp8e5 -
> fp16 -
> bf16 -
> fp32 -
> fp64 -
> *int32 b
> *fp32 c
> &fp32 -
> bool:1 d
> bool:0 e
> int:0 e
> int:1 d
> int:-1 d
> int:100 d
> int:200 d
> int:-200 d
> int:40000 d
> int:70000 d
> int:3000000000 d
> int:-3000000000 d
> int:1099511627776 d
> int:9223372036854775808 d
> int:18446744073709551616 d
> float:0000000000000000 e
> float:3fe0000000000000 d
> float:bfe0000000000000 d
> float:37a16c262777579c d
> float:7e37e43c8800759c d
> none e
> float:8000000000000000 e
> int:2147483647 d
> int:2147483648 d
> int:4294967295 d
> int:4294967296 d
> int:9223372036854775807 d
> int:18446744073709551615 d
> int:-2147483648 d
> int:-2147483649 d
> int:-9223372036854775808 d
> int:-9223372036854775809 d
> float:3810000000000000 d
> float:380fffffffffffff d
> float:47efffffe0000000 d
> float:47efffffe0000001 d
> float:7ff0000000000000 d
> float:fff0000000000000 d
> float:7ff8000000000000 d
> float:4000000000000000 d
> float:0000000000000001 d
> str: e
> str:ab d
> str:b d
> dtype d
> dtype:int32 d
> int:1,int:2 d
> () e
> int32,fp32 d
# abs
| value
= a int1
= b int8 | absi i8
= c int16 | absi i16
= d int32 | absi i32
= e int64 | absi i64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp8e4nv | absf f8E4M3FN
= k fp8e5 | absf f8E5M2
= l fp16 | absf f16
= m bf16 | absf bf16
= n fp32 | absf f32
= o fp64 | absf f64
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 f
> uint16 g
> uint32 h
> uint64 i
> fp8e4nv j
> fp8e5 k
> fp16 l
> bf16 m
> fp32 n
> fp64 o
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 a
> bool:0 a
> int:0 d
> int:1 d
> int:-1 d
> int:100 d
> int:200 d
> int:-200 d
> int:40000 d
> int:70000 d
> int:3000000000 h
> int:-3000000000 e
> int:1099511627776 e
> int:9223372036854775808 i
> int:18446744073709551616 -
> float:0000000000000000 n
> float:3fe0000000000000 n
> float:bfe0000000000000 n
> float:37a16c262777579c o
> float:7e37e43c8800759c o
> none -
> float:8000000000000000 n
> int:2147483647 d
> int:2147483648 h
> int:4294967295 h
> int:4294967296 e
> int:9223372036854775807 e
> int:18446744073709551615 i
> int:-2147483648 d
> int:-2147483649 e
> int:-9223372036854775808 e
> int:-9223372036854775809 -
> float:3810000000000000 n
> float:380fffffffffffff o
> float:47efffffe0000000 n
> float:47efffffe0000001 o
> float:7ff0000000000000 n
> float:fff0000000000000 n
> float:7ff8000000000000 n
> float:4000000000000000 n
> float:0000000000000001 o
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# assign
| value
= a int1
= b int8
= c int16
= d int32
= e int64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp8e4nv
= k fp8e5
= l fp16
= m bf16
= n fp32
= o fp64
= p *int32
= q *fp32
= r &fp32
= s none
= t dtype:fp32
= u dtype:int32
= v (int32, int32)
= w ()
= x (int32, fp32)
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 f
> uint16 g
> uint32 h
> uint64 i
> fp8e4nv j
> fp8e5 k
> fp16 l
> bf16 m
> fp32 n
> fp64 o
> *int32 p
> *fp32 q
> &fp32 r
> bool:1 a
> bool:0 a
> int:0 d
> int:1 d
> int:-1 d
> int:100 d
> int:200 d
> int:-200 d
> int:40000 d
> int:70000 d
> int:3000000000 h
> int:-3000000000 e
> int:1099511627776 e
> int:9223372036854775808 i
> int:18446744073709551616 -
> float:0000000000000000 n
> float:3fe0000000000000 n
> float:bfe0000000000000 n
> float:37a16c262777579c o
> float:7e37e43c8800759c o
> none s
> float:8000000000000000 n
> int:2147483647 d
> int:2147483648 h
> int:4294967295 h
> int:4294967296 e
> int:9223372036854775807 e
> int:18446744073709551615 i
> int:-2147483648 d
> int:-2147483649 e
> int:-9223372036854775808 e
> int:-9223372036854775809 -
> float:3810000000000000 n
> float:380fffffffffffff o
> float:47efffffe0000000 n
> float:47efffffe0000001 o
> float:7ff0000000000000 n
> float:fff0000000000000 n
> float:7ff8000000000000 n
> float:4000000000000000 n
> float:0000000000000001 o
> str: -
> str:ab -
> str:b -
> dtype t
> dtype:int32 u
> int:1,int:2 v
> () w
> int32,fp32 x
# to_tensor
| value
= a int1
= b int8
= c int16
= d int32
= e int64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp8e4nv
= k fp8e5
= l fp16
= m bf16
= n fp32
= o fp64
= p *int32
= q *fp32
= r &fp32
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 f
> uint16 g
> uint32 h
> uint64 i
> fp8e4nv j
> fp8e5 k
> fp16 l
> bf16 m
> fp32 n
> fp64 o
> *int32 p
> *fp32 q
> &fp32 r
> bool:1 a
> bool:0 a
> int:0 d
> int:1 d
> int:-1 d
> int:100 d
> int:200 d
> int:-200 d
> int:40000 d
> int:70000 d
> int:3000000000 h
> int:-3000000000 e
> int:1099511627776 e
> int:9223372036854775808 i
> int:18446744073709551616 -
> float:0000000000000000 n
> float:3fe0000000000000 n
> float:bfe0000000000000 n
> float:37a16c262777579c o
> float:7e37e43c8800759c o
> none -
> float:8000000000000000 n
> int:2147483647 d
> int:2147483648 h
> int:4294967295 h
> int:4294967296 e
> int:9223372036854775807 e
> int:18446744073709551615 i
> int:-2147483648 d
> int:-2147483649 e
> int:-9223372036854775808 e
> int:-9223372036854775809 -
> float:3810000000000000 n
> float:380fffffffffffff o
> float:47efffffe0000000 n
> float:47efffffe0000001 o
> float:7ff0000000000000 n
> float:fff0000000000000 n
> float:7ff8000000000000 n
> float:4000000000000000 n
> float:0000000000000001 o
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# if_condition
| value
= a int32
= b int32 | cmpi.ne i8
= c int32 | cmpi.ne i16
= d int32 | cmpi.ne i32
= e int32 | cmpi.ne i64
= f int32 | extf f16 f32;cmpf.une f32
= g int32 | extf bf16 f32;cmpf.une f32
= h int32 | cmpf.une f32
= i int32 | cmpf.une f64
= j int32 | ptr_to_int *i32 i64;cmpi.ne i64
= k int32 | ptr_to_int *f32 i64;cmpi.ne i64
= l fp32
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 b
> uint16 c
> uint32 d
> uint64 e
> fp8e4nv -
> fp8e5 -
> fp16 f
> bf16 g
> fp32 h
> fp64 i
> *int32 j
> *fp32 k
> &fp32 -
> bool:1 a
> bool:0 l
> int:0 l
> int:1 a
> int:-1 a
> int:100 a
> int:200 a
> int:-200 a
> int:40000 a
> int:70000 a
> int:3000000000 a
> int:-3000000000 a
> int:1099511627776 a
> int:9223372036854775808 a
> int:18446744073709551616 a
> float:0000000000000000 -
> float:3fe0000000000000 -
> float:bfe0000000000000 -
> float:37a16c262777579c -
> float:7e37e43c8800759c -
> none l
> float:8000000000000000 -
> int:2147483647 a
> int:2147483648 a
> int:4294967295 a
> int:4294967296 a
> int:9223372036854775807 a
> int:18446744073709551615 a
> int:-2147483648 a
> int:-2147483649 a
> int:-9223372036854775808 a
> int:-9223372036854775809 a
> float:3810000000000000 -
> float:380fffffffffffff -
> float:47efffffe0000000 -
> float:47efffffe0000001 -
> float:7ff0000000000000 -
> float:fff0000000000000 -
> float:7ff8000000000000 -
> float:4000000000000000 -
> float:0000000000000001 -
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# while_condition
| value
= a K int:1
> int1 a
> int8 -
> int16 -
> int32 -
> int64 -
> uint8 -
> uint16 -
> uint32 -
> uint64 -
> fp8e4nv -
> fp8e5 -
> fp16 -
> bf16 -
> fp32 -
> fp64 -
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 -
> bool:0 -
> int:0 -
> int:1 -
> int:-1 -
> int:100 -
> int:200 -
> int:-200 -
> int:40000 -
> int:70000 -
> int:3000000000 -
> int:-3000000000 -
> int:1099511627776 -
> int:9223372036854775808 -
> int:18446744073709551616 -
> float:0000000000000000 -
> float:3fe0000000000000 -
> float:bfe0000000000000 -
> float:37a16c262777579c -
> float:7e37e43c8800759c -
> none -
> float:8000000000000000 -
> int:2147483647 -
> int:2147483648 -
> int:4294967295 -
> int:4294967296 -
> int:9223372036854775807 -
> int:18446744073709551615 -
> int:-2147483648 -
> int:-2147483649 -
> int:-9223372036854775808 -
> int:-9223372036854775809 -
> float:3810000000000000 -
> float:380fffffffffffff -
> float:47efffffe0000000 -
> float:47efffffe0000001 -
> float:7ff0000000000000 -
> float:fff0000000000000 -
> float:7ff8000000000000 -
> float:4000000000000000 -
> float:0000000000000001 -
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# where_condition
| value
= a int32 | select i32
= b int32 | cmpi.ne i8;select i32
= c int32 | cmpi.ne i16;select i32
= d int32 | cmpi.ne i32;select i32
= e int32 | cmpi.ne i64;select i32
= f int32 | extf f16 f32;cmpf.une f32;select i32
= g int32 | extf bf16 f32;cmpf.une f32;select i32
= h int32 | cmpf.une f32;select i32
= i int32 | cmpf.une f64;select i32
= j int32 | ptr_to_int *i32 i64;cmpi.ne i64;select i32
= k int32 | ptr_to_int *f32 i64;cmpi.ne i64;select i32
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 b
> uint16 c
> uint32 d
> uint64 e
> fp8e4nv -
> fp8e5 -
> fp16 f
> bf16 g
> fp32 h
> fp64 i
> *int32 j
> *fp32 k
> &fp32 -
> bool:1 a
> bool:0 a
> int:0 d
> int:1 d
> int:-1 d
> int:100 d
> int:200 d
> int:-200 d
> int:40000 d
> int:70000 d
> int:3000000000 d
> int:-3000000000 e
> int:1099511627776 e
> int:9223372036854775808 e
> int:18446744073709551616 -
> float:0000000000000000 h
> float:3fe0000000000000 h
> float:bfe0000000000000 h
> float:37a16c262777579c i
> float:7e37e43c8800759c i
> none -
> float:8000000000000000 h
> int:2147483647 d
> int:2147483648 d
> int:4294967295 d
> int:4294967296 e
> int:9223372036854775807 e
> int:18446744073709551615 e
> int:-2147483648 d
> int:-2147483649 e
> int:-9223372036854775808 e
> int:-9223372036854775809 -
> float:3810000000000000 h
> float:380fffffffffffff i
> float:47efffffe0000000 h
> float:47efffffe0000001 i
> float:7ff0000000000000 h
> float:fff0000000000000 h
> float:7ff8000000000000 h
> float:4000000000000000 h
> float:0000000000000001 i
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# ifexp_condition
| value
= a int32
= b int32 | cmpi.ne i8
= c int32 | cmpi.ne i16
= d int32 | cmpi.ne i32
= e int32 | cmpi.ne i64
= f int32 | extf f16 f32;cmpf.une f32
= g int32 | extf bf16 f32;cmpf.une f32
= h int32 | cmpf.une f32
= i int32 | cmpf.une f64
= j int32 | ptr_to_int *i32 i64;cmpi.ne i64
= k int32 | ptr_to_int *f32 i64;cmpi.ne i64
= l K int:1
= m K int:2
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 b
> uint16 c
> uint32 d
> uint64 e
> fp8e4nv -
> fp8e5 -
> fp16 f
> bf16 g
> fp32 h
> fp64 i
> *int32 j
> *fp32 k
> &fp32 -
> bool:1 l
> bool:0 m
> int:0 m
> int:1 l
> int:-1 l
> int:100 l
> int:200 l
> int:-200 l
> int:40000 l
> int:70000 l
> int:3000000000 l
> int:-3000000000 l
> int:1099511627776 l
> int:9223372036854775808 l
> int:18446744073709551616 l
> float:0000000000000000 -
> float:3fe0000000000000 -
> float:bfe0000000000000 -
> float:37a16c262777579c -
> float:7e37e43c8800759c -
> none m
> float:8000000000000000 -
> int:2147483647 l
> int:2147483648 l
> int:4294967295 l
> int:4294967296 l
> int:9223372036854775807 l
> int:18446744073709551615 l
> int:-2147483648 l
> int:-2147483649 l
> int:-9223372036854775808 l
> int:-9223372036854775809 l
> float:3810000000000000 -
> float:380fffffffffffff -
> float:47efffffe0000000 -
> float:47efffffe0000001 -
> float:7ff0000000000000 -
> float:fff0000000000000 -
> float:7ff8000000000000 -
> float:4000000000000000 -
> float:0000000000000001 -
> str: -
> str:ab -
> str:b -
> dtype -
> dtype:int32 -
> int:1,int:2 -
> () -
> int32,fp32 -
# math
| exp exp2 log log2 sin cos sqrt rsqrt erf floor ceil sqrt_rn
= a fp32 | exp f32
= b fp32 | exp2 f32
= c fp32 | log f32
= d fp32 | log2 f32
= e fp32 | sin f32
= f fp32 | cos f32
= g fp32 | sqrt f32
= h fp32 | rsqrt f32
= i fp32 | erf f32
= j fp32 | floor f32
= k fp32 | ceil f32
= l fp32 | precise_sqrt f32
= m fp64 | exp f64
= n fp64 | exp2 f64
= o fp64 | log f64
= p fp64 | log2 f64
= q fp64 | sin f64
= r fp64 | cos f64
= s fp64 | sqrt f64
= t fp64 | rsqrt f64
= u fp64 | erf f64
= v fp64 | floor f64
= w fp64 | ceil f64
> int1 ------------
> int8 ------------
> int16 ------------
> int32 ------------
> int64 ------------
> uint8 ------------
> uint16 ------------
> uint32 ------------
> uint64 ------------
> fp8e4nv ------------
> fp8e5 ------------
> fp16 ------------
> bf16 ------------
> fp32 abcdefghijkl
> fp64 mnopqrstuvw-
> *int32 ------------
> *fp32 ------------
> &fp32 ------------
> bool:1 ------------
> bool:0 ------------
> int:0 ------------
> int:1 ------------
> int:-1 ------------
> int:100 ------------
> int:200 ------------
> int:-200 ------------
> int:40000 ------------
> int:70000 ------------
> int:3000000000 ------------
> int:-3000000000 ------------
> int:1099511627776 ------------
> int:9223372036854775808 ------------
> int:18446744073709551616 ------------
> float:0000000000000000 abcdefghijkl
> float:3fe0000000000000 abcdefghijkl
> float:bfe0000000000000 abcdefghijkl
> float:37a16c262777579c mnopqrstuvw!
> float:7e37e43c8800759c mnopqrstuvw!
> none ------------
> float:8000000000000000 abcdefghijkl
> int:2147483647 ------------
> int:2147483648 ------------
> int:4294967295 ------------
> int:4294967296 ------------
> int:9223372036854775807 ------------
> int:18446744073709551615 ------------
> int:-2147483648 ------------
> int:-2147483649 ------------
> int:-9223372036854775808 ------------
> int:-9223372036854775809 ------------
> float:3810000000000000 abcdefghijkl
> float:380fffffffffffff mnopqrstuvw!
> float:47efffffe0000000 abcdefghijkl
> float:47efffffe0000001 mnopqrstuvw!
> float:7ff0000000000000 abcdefghijkl
> float:fff0000000000000 abcdefghijkl
> float:7ff8000000000000 abcdefghijkl
> float:4000000000000000 abcdefghijkl
> float:0000000000000001 mnopqrstuvw!
# libdevice
| exp log expm1 log1p rsqrt tanh tan atan cosh sinh erf llrint finitef isfinited
= a fp32 | extern_elementwise f32
= b int64 | extern_elementwise f32
= c int1 | extern_elementwise f32;cmpi.ne i32
= d fp64 | extern_elementwise f64
= e int64 | extern_elementwise f64
= f int1 | extern_elementwise f64;cmpi.ne i32
> int1 --------------
> int8 --------------
> int16 --------------
> int32 --------------
> int64 --------------
> uint8 --------------
> uint16 --------------
> uint32 --------------
> uint64 --------------
> fp8e4nv --------------
> fp8e5 --------------
> fp16 --------------
> bf16 --------------
> fp32 aaaaaaaaaaabc-
> fp64 ddddddddddde-f
> *int32 --------------
> *fp32 --------------
> &fp32 --------------
> bool:1 --------------
> bool:0 --------------
> int:0 --------------
> int:1 --------------
> int:-1 --------------
> int:100 --------------
> int:200 --------------
> int:-200 --------------
> int:40000 --------------
> int:70000 --------------
> int:3000000000 --------------
> int:-3000000000 --------------
> int:1099511627776 --------------
> int:9223372036854775808 --------------
> int:18446744073709551616 --------------
> float:0000000000000000 aaaaaaaaaaabc-
> float:3fe0000000000000 aaaaaaaaaaabc-
> float:bfe0000000000000 aaaaaaaaaaabc-
> float:37a16c262777579c ddddddddddde-f
> float:7e37e43c8800759c ddddddddddde-f
> none --------------
# libdevice_pow
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a fp32 | extern_elementwise f32
= b fp64 | extern_elementwise f64
> int1 ---------------------------------------
> int8 ---------------------------------------
> int16 ---------------------------------------
> int32 ---------------------------------------
> int64 ---------------------------------------
> uint8 ---------------------------------------
> uint16 ---------------------------------------
> uint32 ---------------------------------------
> uint64 ---------------------------------------
> fp8e4nv ---------------------------------------
> fp8e5 ---------------------------------------
> fp16 ---------------------------------------
> bf16 ---------------------------------------
> fp32 ---a---------a------aaaaaaaa-----aaa---
> fp64 ---b----------b-----bbbbbbbb--------bb-
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 ---------------------------------------
> bool:0 ---------------------------------------
> int:0 ---------------------------------------
> int:1 ---------------------------------------
> int:-1 ---------------------------------------
> int:100 ---------------------------------------
> int:200 ---------------------------------------
> int:-200 ---------------------------------------
> int:40000 ---------------------------------------
> int:70000 ---------------------------------------
> int:3000000000 ---------------------------------------
> int:-3000000000 ---------------------------------------
> int:1099511627776 ---------------------------------------
> int:9223372036854775808 ---------------------------------------
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 ---a---------a------aaaaaaaa-----aaa---
> float:3fe0000000000000 ---a---------a------aaaaaaaa-----aaa---
> float:bfe0000000000000 ---a---------a------aaaaaaaa-----aaa---
> float:37a16c262777579c ---b----------b-----bbbbbbbb--------bb-
> float:7e37e43c8800759c ---b----------b-----bbbbbbbb--------bb-
> none ---------------------------------------
# sigmoid
| value
= a fp32
= b fp64
> int1 -
> int8 -
> int16 -
> int32 -
> int64 -
> uint8 -
> uint16 -
> uint32 -
> uint64 -
> fp8e4nv -
> fp8e5 -
> fp16 -
> bf16 -
> fp32 a
> fp64 b
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 -
> bool:0 -
> int:0 -
> int:1 -
> int:-1 -
> int:100 -
> int:200 -
> int:-200 -
> int:40000 -
> int:70000 -
> int:3000000000 -
> int:-3000000000 -
> int:1099511627776 -
> int:9223372036854775808 -
> int:18446744073709551616 -
> float:0000000000000000 a
> float:3fe0000000000000 a
> float:bfe0000000000000 a
> float:37a16c262777579c b
> float:7e37e43c8800759c b
> none -
# cast
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int1
= ab int8 | extui i1 i8
= ac int16 | extui i1 i16
= ad int32 | extui i1 i32
= ae int64 | extui i1 i64
= af uint8 | extui i1 i8
= ag uint16 | extui i1 i16
= ah uint32 | extui i1 i32
= ai uint64 | extui i1 i64
= aj fp16 | uitofp i1 f16
= ak bf16 | uitofp i1 bf16
= al fp32 | uitofp i1 f32
= am fp64 | uitofp i1 f64
= an int1 | cmpi.ne i8
= ao int8
= ap int16 | extsi i8 i16
= aq int32 | extsi i8 i32
= ar int64 | extsi i8 i64
= as uint8
= at uint16 | extsi i8 i16
= au uint32 | extsi i8 i32
= av uint64 | extsi i8 i64
= aw fp16 | sitofp i8 f16
= ax bf16 | sitofp i8 bf16
= ay fp32 | sitofp i8 f32
= az fp64 | sitofp i8 f64
= aA int1 | cmpi.ne i16
= aB int8 | trunci i16 i8
= aC int16
= aD int32 | extsi i16 i32
= aE int64 | extsi i16 i64
= aF uint8 | trunci i16 i8
= aG uint16
= aH uint32 | extsi i16 i32
= aI uint64 | extsi i16 i64
= aJ fp16 | sitofp i16 f16
= aK bf16 | sitofp i16 bf16
= aL fp32 | sitofp i16 f32
= aM fp64 | sitofp i16 f64
= aN int1 | cmpi.ne i32
= aO int8 | trunci i32 i8
= aP int16 | trunci i32 i16
= aQ int32
= aR int64 | extsi i32 i64
= aS uint8 | trunci i32 i8
= aT uint16 | trunci i32 i16
= aU uint32
= aV uint64 | extsi i32 i64
= aW fp16 | sitofp i32 f16
= aX bf16 | sitofp i32 bf16
= aY fp32 | sitofp i32 f32
= aZ fp64 | sitofp i32 f64
= a0 int1 | cmpi.ne i64
= a1 int8 | trunci i64 i8
= a2 int16 | trunci i64 i16
= a3 int32 | trunci i64 i32
= a4 int64
= a5 uint8 | trunci i64 i8
= a6 uint16 | trunci i64 i16
= a7 uint32 | trunci i64 i32
= a8 uint64
= a9 fp16 | sitofp i64 f16
= ba bf16 | sitofp i64 bf16
= bb fp32 | sitofp i64 f32
= bc fp64 | sitofp i64 f64
= bd int16 | extui i8 i16
= be int32 | extui i8 i32
= bf int64 | extui i8 i64
= bg uint16 | extui i8 i16
= bh uint32 | extui i8 i32
= bi uint64 | extui i8 i64
= bj fp16 | uitofp i8 f16
= bk bf16 | uitofp i8 bf16
= bl fp32 | uitofp i8 f32
= bm fp64 | uitofp i8 f64
= bn int32 | extui i16 i32
= bo int64 | extui i16 i64
= bp uint32 | extui i16 i32
= bq uint64 | extui i16 i64
= br fp16 | uitofp i16 f16
= bs bf16 | uitofp i16 bf16
= bt fp32 | uitofp i16 f32
= bu fp64 | uitofp i16 f64
= bv int64 | extui i32 i64
= bw uint64 | extui i32 i64
= bx fp16 | uitofp i32 f16
= by bf16 | uitofp i32 bf16
= bz fp32 | uitofp i32 f32
= bA fp64 | uitofp i32 f64
= bB fp16 | uitofp i64 f16
= bC bf16 | uitofp i64 bf16
= bD fp32 | uitofp i64 f32
= bE fp64 | uitofp i64 f64
= bF fp8e4nv
= bG fp16 | fp_to_fp f8E4M3FN f16
= bH bf16 | fp_to_fp f8E4M3FN bf16
= bI fp32 | fp_to_fp f8E4M3FN f32
= bJ fp8e5
= bK fp16 | fp_to_fp f8E5M2 f16
= bL bf16 | fp_to_fp f8E5M2 bf16
= bM fp32 | fp_to_fp f8E5M2 f32
= bN int1 | extf f16 f32;cmpf.une f32
= bO int8 | extf f16 f32;fptosi f32 i8
= bP int16 | extf f16 f32;fptosi f32 i16
= bQ int32 | extf f16 f32;fptosi f32 i32
= bR int64 | extf f16 f32;fptosi f32 i64
= bS uint8 | extf f16 f32;fptoui f32 i8
= bT uint16 | extf f16 f32;fptoui f32 i16
= bU uint32 | extf f16 f32;fptoui f32 i32
= bV uint64 | extf f16 f32;fptoui f32 i64
= bW fp8e4nv | fp_to_fp f16 f8E4M3FN rtne
= bX fp8e5 | fp_to_fp f16 f8E5M2 rtne
= bY fp16
= bZ bf16 | extf f16 f32;truncf f32 bf16
= b0 fp32 | extf f16 f32
= b1 fp64 | extf f16 f32;extf f32 f64
= b2 int1 | extf bf16 f32;cmpf.une f32
= b3 int8 | extf bf16 f32;fptosi f32 i8
= b4 int16 | extf bf16 f32;fptosi f32 i16
= b5 int32 | extf bf16 f32;fptosi f32 i32
= b6 int64 | extf bf16 f32;fptosi f32 i64
= b7 uint8 | extf bf16 f32;fptoui f32 i8
= b8 uint16 | extf bf16 f32;fptoui f32 i16
= b9 uint32 | extf bf16 f32;fptoui f32 i32
= ca uint64 | extf bf16 f32;fptoui f32 i64
= cb fp8e4nv | fp_to_fp bf16 f8E4M3FN rtne
= cc fp8e5 | fp_to_fp bf16 f8E5M2 rtne
= cd fp16 | extf bf16 f32;truncf f32 f16
= ce bf16
= cf fp32 | extf bf16 f32
= cg fp64 | extf bf16 f32;extf f32 f64
= ch int1 | cmpf.une f32
= ci int8 | fptosi f32 i8
= cj int16 | fptosi f32 i16
= ck int32 | fptosi f32 i32
= cl int64 | fptosi f32 i64
= cm uint8 | fptoui f32 i8
= cn uint16 | fptoui f32 i16
= co uint32 | fptoui f32 i32
= cp uint64 | fptoui f32 i64
= cq fp8e4nv | fp_to_fp f32 f8E4M3FN rtne
= cr fp8e5 | fp_to_fp f32 f8E5M2 rtne
= cs fp16 | truncf f32 f16
= ct bf16 | truncf f32 bf16
= cu fp32
= cv fp64 | extf f32 f64
= cw int1 | cmpf.une f64
= cx int8 | fptosi f64 i8
= cy int16 | fptosi f64 i16
= cz int32 | fptosi f64 i32
= cA int64 | fptosi f64 i64
= cB uint8 | fptoui f64 i8
= cC uint16 | fptoui f64 i16
= cD uint32 | fptoui f64 i32
= cE uint64 | fptoui f64 i64
= cF fp16 | truncf f64 f16
= cG bf16 | truncf f64 bf16
= cH fp32 | truncf f64 f32
= cI fp64
= cJ int1 | ptr_to_int *i32 i64;cmpi.ne i64
= cK int64 | ptr_to_int *i32 i64
= cL uint64 | ptr_to_int *i32 i64
= cM int1 | ptr_to_int *f32 i64;cmpi.ne i64
= cN int64 | ptr_to_int *f32 i64
= cO uint64 | ptr_to_int *f32 i64
> int1 aaabacadaeafagahai----ajakalam
> int8 anaoapaqarasatauav----awaxayaz
> int16 aAaBaCaDaEaFaGaHaI----aJaKaLaM
> int32 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int64 a0a1a2a3a4a5a6a7a8----a9babbbc
> uint8 anaobdbebfasbgbhbi----bjbkblbm
> uint16 aAaBaCbnboaFaGbpbq----brbsbtbu
> uint32 aNaOaPaQbvaSaTaUbw----bxbybzbA
> uint64 a0a1a2a3a4a5a6a7a8----bBbCbDbE
> fp8e4nv ------------------bF!!bGbHbI!!
> fp8e5 ------------------!!bJbKbLbM!!
> fp16 bNbObPbQbRbSbTbUbVbWbXbYbZb0b1
> bf16 b2b3b4b5b6b7b8b9cacbcccdcecfcg
> fp32 chcicjckclcmcncocpcqcrcsctcucv
> fp64 cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> *int32 cJ------cK------cL------------
> *fp32 cM------cN------cO------------
> &fp32 ------------------------------
> bool:1 aaabacadaeafagahai----ajakalam
> bool:0 aaabacadaeafagahai----ajakalam
> int:0 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:1 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:-1 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:100 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:200 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:-200 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:40000 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:70000 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:3000000000 aNaOaPaQbvaSaTaUbw----bxbybzbA
> int:-3000000000 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:1099511627776 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:9223372036854775808 a0a1a2a3a4a5a6a7a8----bBbCbDbE
> int:18446744073709551616 ------------------------------
> float:0000000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:3fe0000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:bfe0000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:37a16c262777579c cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> float:7e37e43c8800759c cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> none ------------------------------
> float:8000000000000000 chcicjckclcmcncocpcqcrcsctcucv
> int:2147483647 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:2147483648 aNaOaPaQbvaSaTaUbw----bxbybzbA
> int:4294967295 aNaOaPaQbvaSaTaUbw----bxbybzbA
> int:4294967296 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:9223372036854775807 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:18446744073709551615 a0a1a2a3a4a5a6a7a8----bBbCbDbE
> int:-2147483648 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:-2147483649 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:-9223372036854775808 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:-9223372036854775809 ------------------------------
> float:3810000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:380fffffffffffff cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> float:47efffffe0000000 chcicjckclcmcncocpcqcrcsctcucv
> float:47efffffe0000001 cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> float:7ff0000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:fff0000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:7ff8000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:4000000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:0000000000000001 cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
# to
| fp32
= a fp32 | uitofp i1 f32
= b fp32 | sitofp i8 f32
= c fp32 | sitofp i16 f32
= d fp32 | sitofp i32 f32
= e fp32 | sitofp i64 f32
= f fp32 | uitofp i8 f32
= g fp32 | uitofp i16 f32
= h fp32 | uitofp i32 f32
= i fp32 | uitofp i64 f32
= j fp32 | fp_to_fp f8E4M3FN f32
= k fp32 | fp_to_fp f8E5M2 f32
= l fp32 | extf f16 f32
= m fp32 | extf bf16 f32
= n fp32
= o fp32 | truncf f64 f32
> int1 a
> int8 b
> int16 c
> int32 d
> int64 e
> uint8 f
> uint16 g
> uint32 h
> uint64 i
> fp8e4nv j
> fp8e5 k
> fp16 l
> bf16 m
> fp32 n
> fp64 o
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 -
> bool:0 -
> int:0 -
> int:1 -
> int:-1 -
> int:100 -
> int:200 -
> int:-200 -
> int:40000 -
> int:70000 -
> int:3000000000 -
> int:-3000000000 -
> int:1099511627776 -
> int:9223372036854775808 -
> int:18446744073709551616 -
> float:0000000000000000 -
> float:3fe0000000000000 -
> float:bfe0000000000000 -
> float:37a16c262777579c -
> float:7e37e43c8800759c -
> none -
# cast_rtz
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a int1
= b int8
= c int16
= d int32
= e int64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp8e4nv
= k fp8e5
= l fp16
= m bf16
= n fp8e5 | fp_to_fp f32 f8E5M2 rtz
= o fp16 | fp_to_fp f32 f16 rtz
= p bf16 | fp_to_fp f32 bf16 rtz
= q fp32
= r fp64
= s fp8e4nv | fp_to_fp f32 f8E4M3FN rtz
> int1 a--------------
> int8 -b-------------
> int16 --c------------
> int32 ---d-----------
> int64 ----e----------
> uint8 -----f---------
> uint16 ------g--------
> uint32 -------h-------
> uint64 --------i------
> fp8e4nv ---------j-----
> fp8e5 ----------k----
> fp16 ---------!!l---
> bf16 ---------!!-m--
> fp32 ---------!nopq-
> fp64 ---------!!!!!r
> *int32 ---------------
> *fp32 ---------------
> &fp32 ---------------
> bool:1 a--------------
> bool:0 a--------------
> int:0 ---d-----------
> int:1 ---d-----------
> int:-1 ---d-----------
> int:100 ---d-----------
> int:200 ---d-----------
> int:-200 ---d-----------
> int:40000 ---d-----------
> int:70000 ---d-----------
> int:3000000000 -------h-------
> int:-3000000000 ----e----------
> int:1099511627776 ----e----------
> int:9223372036854775808 --------i------
> int:18446744073709551616 ---------------
> float:0000000000000000 ---------snopq-
> float:3fe0000000000000 ---------!nopq-
> float:bfe0000000000000 ---------!nopq-
> float:37a16c262777579c ---------!!!!!r
> float:7e37e43c8800759c ---------!!!!!r
> none ---------------
# cast_rtne
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a int1
= b int8
= c int16
= d int32
= e int64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp8e4nv
= k fp8e5
= l fp8e4nv | fp_to_fp f16 f8E4M3FN rtne
= m fp8e5 | fp_to_fp f16 f8E5M2 rtne
= n fp16
= o fp8e4nv | fp_to_fp bf16 f8E4M3FN rtne
= p fp8e5 | fp_to_fp bf16 f8E5M2 rtne
= q bf16
= r fp8e4nv | fp_to_fp f32 f8E4M3FN rtne
= s fp8e5 | fp_to_fp f32 f8E5M2 rtne
= t fp16 | truncf f32 f16
= u bf16 | truncf f32 bf16
= v fp32
= w fp16 | truncf f64 f16
= x bf16 | truncf f64 bf16
= y fp32 | truncf f64 f32
= z fp64
> int1 a--------------
> int8 -b-------------
> int16 --c------------
> int32 ---d-----------
> int64 ----e----------
> uint8 -----f---------
> uint16 ------g--------
> uint32 -------h-------
> uint64 --------i------
> fp8e4nv ---------j-----
> fp8e5 ----------k----
> fp16 ---------lmn---
> bf16 ---------op-q--
> fp32 ---------rstuv-
> fp64 ---------!!wxyz
> *int32 ---------------
> *fp32 ---------------
> &fp32 ---------------
> bool:1 a--------------
> bool:0 a--------------
> int:0 ---d-----------
> int:1 ---d-----------
> int:-1 ---d-----------
> int:100 ---d-----------
> int:200 ---d-----------
> int:-200 ---d-----------
> int:40000 ---d-----------
> int:70000 ---d-----------
> int:3000000000 -------h-------
> int:-3000000000 ----e----------
> int:1099511627776 ----e----------
> int:9223372036854775808 --------i------
> int:18446744073709551616 ---------------
> float:0000000000000000 ---------rstuv-
> float:3fe0000000000000 ---------rstuv-
> float:bfe0000000000000 ---------rstuv-
> float:37a16c262777579c ---------!!wxyz
> float:7e37e43c8800759c ---------!!wxyz
> none ---------------
# bitcast
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a int1
= b int8
= c uint8
= d fp8e4nv | bitcast i8 f8E4M3FN
= e fp8e5 | bitcast i8 f8E5M2
= f int16
= g uint16
= h fp16 | bitcast i16 f16
= i bf16 | bitcast i16 bf16
= j int32
= k uint32
= l fp32 | bitcast i32 f32
= m int64
= n uint64
= o fp64 | bitcast i64 f64
= p int8 | bitcast f8E4M3FN i8
= q uint8 | bitcast f8E4M3FN i8
= r fp8e4nv
= s fp8e5 | bitcast f8E4M3FN f8E5M2
= t int8 | bitcast f8E5M2 i8
= u uint8 | bitcast f8E5M2 i8
= v fp8e4nv | bitcast f8E5M2 f8E4M3FN
= w fp8e5
= x int16 | bitcast f16 i16
= y uint16 | bitcast f16 i16
= z fp16
= A bf16 | bitcast f16 bf16
= B int16 | bitcast bf16 i16
= C uint16 | bitcast bf16 i16
= D fp16 | bitcast bf16 f16
= E bf16
= F int32 | bitcast f32 i32
= G uint32 | bitcast f32 i32
= H fp32
= I int64 | bitcast f64 i64
= J uint64 | bitcast f64 i64
= K fp64
= L int1 | ptr_to_int *i32 i64;cmpi.ne i64
= M int64 | ptr_to_int *i32 i64
= N uint64 | ptr_to_int *i32 i64
= O int1 | ptr_to_int *f32 i64;cmpi.ne i64
= P int64 | ptr_to_int *f32 i64
= Q uint64 | ptr_to_int *f32 i64
> int1 a--------------
> int8 -b---c---de----
> int16 --f---g----hi--
> int32 ---j---k-----l-
> int64 ----m---n-----o
> uint8 -b---c---de----
> uint16 --f---g----hi--
> uint32 ---j---k-----l-
> uint64 ----m---n-----o
> fp8e4nv -p---q---rs----
> fp8e5 -t---u---vw----
> fp16 --x---y----zA--
> bf16 --B---C----DE--
> fp32 ---F---G-----H-
> fp64 ----I---J-----K
> *int32 L---M---N------
> *fp32 O---P---Q------
> &fp32 ---------------
> bool:1 a--------------
> bool:0 a--------------
> int:0 ---j---k-----l-
> int:1 ---j---k-----l-
> int:-1 ---j---k-----l-
> int:100 ---j---k-----l-
> int:200 ---j---k-----l-
> int:-200 ---j---k-----l-
> int:40000 ---j---k-----l-
> int:70000 ---j---k-----l-
> int:3000000000 ---j---k-----l-
> int:-3000000000 ----m---n-----o
> int:1099511627776 ----m---n-----o
> int:9223372036854775808 ----m---n-----o
> int:18446744073709551616 ---------------
> float:0000000000000000 ---F---G-----H-
> float:3fe0000000000000 ---F---G-----H-
> float:bfe0000000000000 ---F---G-----H-
> float:37a16c262777579c ----I---J-----K
> float:7e37e43c8800759c ----I---J-----K
> none ---------------
# full
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int1
= ab int8 | extui i1 i8
= ac int16 | extui i1 i16
= ad int32 | extui i1 i32
= ae int64 | extui i1 i64
= af uint8 | extui i1 i8
= ag uint16 | extui i1 i16
= ah uint32 | extui i1 i32
= ai uint64 | extui i1 i64
= aj fp16 | uitofp i1 f16
= ak bf16 | uitofp i1 bf16
= al fp32 | uitofp i1 f32
= am fp64 | uitofp i1 f64
= an int1 | cmpi.ne i8
= ao int8
= ap int16 | extsi i8 i16
= aq int32 | extsi i8 i32
= ar int64 | extsi i8 i64
= as uint8
= at uint16 | extsi i8 i16
= au uint32 | extsi i8 i32
= av uint64 | extsi i8 i64
= aw fp16 | sitofp i8 f16
= ax bf16 | sitofp i8 bf16
= ay fp32 | sitofp i8 f32
= az fp64 | sitofp i8 f64
= aA int1 | cmpi.ne i16
= aB int8 | trunci i16 i8
= aC int16
= aD int32 | extsi i16 i32
= aE int64 | extsi i16 i64
= aF uint8 | trunci i16 i8
= aG uint16
= aH uint32 | extsi i16 i32
= aI uint64 | extsi i16 i64
= aJ fp16 | sitofp i16 f16
= aK bf16 | sitofp i16 bf16
= aL fp32 | sitofp i16 f32
= aM fp64 | sitofp i16 f64
= aN int1 | cmpi.ne i32
= aO int8 | trunci i32 i8
= aP int16 | trunci i32 i16
= aQ int32
= aR int64 | extsi i32 i64
= aS uint8 | trunci i32 i8
= aT uint16 | trunci i32 i16
= aU uint32
= aV uint64 | extsi i32 i64
= aW fp16 | sitofp i32 f16
= aX bf16 | sitofp i32 bf16
= aY fp32 | sitofp i32 f32
= aZ fp64 | sitofp i32 f64
= a0 int1 | cmpi.ne i64
= a1 int8 | trunci i64 i8
= a2 int16 | trunci i64 i16
= a3 int32 | trunci i64 i32
= a4 int64
= a5 uint8 | trunci i64 i8
= a6 uint16 | trunci i64 i16
= a7 uint32 | trunci i64 i32
= a8 uint64
= a9 fp16 | sitofp i64 f16
= ba bf16 | sitofp i64 bf16
= bb fp32 | sitofp i64 f32
= bc fp64 | sitofp i64 f64
= bd int16 | extui i8 i16
= be int32 | extui i8 i32
= bf int64 | extui i8 i64
= bg uint16 | extui i8 i16
= bh uint32 | extui i8 i32
= bi uint64 | extui i8 i64
= bj fp16 | uitofp i8 f16
= bk bf16 | uitofp i8 bf16
= bl fp32 | uitofp i8 f32
= bm fp64 | uitofp i8 f64
= bn int32 | extui i16 i32
= bo int64 | extui i16 i64
= bp uint32 | extui i16 i32
= bq uint64 | extui i16 i64
= br fp16 | uitofp i16 f16
= bs bf16 | uitofp i16 bf16
= bt fp32 | uitofp i16 f32
= bu fp64 | uitofp i16 f64
= bv int64 | extui i32 i64
= bw uint64 | extui i32 i64
= bx fp16 | uitofp i32 f16
= by bf16 | uitofp i32 bf16
= bz fp32 | uitofp i32 f32
= bA fp64 | uitofp i32 f64
= bB fp16 | uitofp i64 f16
= bC bf16 | uitofp i64 bf16
= bD fp32 | uitofp i64 f32
= bE fp64 | uitofp i64 f64
= bF fp8e4nv
= bG fp16 | fp_to_fp f8E4M3FN f16
= bH bf16 | fp_to_fp f8E4M3FN bf16
= bI fp32 | fp_to_fp f8E4M3FN f32
= bJ fp8e5
= bK fp16 | fp_to_fp f8E5M2 f16
= bL bf16 | fp_to_fp f8E5M2 bf16
= bM fp32 | fp_to_fp f8E5M2 f32
= bN int1 | extf f16 f32;cmpf.une f32
= bO int8 | extf f16 f32;fptosi f32 i8
= bP int16 | extf f16 f32;fptosi f32 i16
= bQ int32 | extf f16 f32;fptosi f32 i32
= bR int64 | extf f16 f32;fptosi f32 i64
= bS uint8 | extf f16 f32;fptoui f32 i8
= bT uint16 | extf f16 f32;fptoui f32 i16
= bU uint32 | extf f16 f32;fptoui f32 i32
= bV uint64 | extf f16 f32;fptoui f32 i64
= bW fp8e4nv | fp_to_fp f16 f8E4M3FN rtne
= bX fp8e5 | fp_to_fp f16 f8E5M2 rtne
= bY fp16
= bZ bf16 | extf f16 f32;truncf f32 bf16
= b0 fp32 | extf f16 f32
= b1 fp64 | extf f16 f32;extf f32 f64
= b2 int1 | extf bf16 f32;cmpf.une f32
= b3 int8 | extf bf16 f32;fptosi f32 i8
= b4 int16 | extf bf16 f32;fptosi f32 i16
= b5 int32 | extf bf16 f32;fptosi f32 i32
= b6 int64 | extf bf16 f32;fptosi f32 i64
= b7 uint8 | extf bf16 f32;fptoui f32 i8
= b8 uint16 | extf bf16 f32;fptoui f32 i16
= b9 uint32 | extf bf16 f32;fptoui f32 i32
= ca uint64 | extf bf16 f32;fptoui f32 i64
= cb fp8e4nv | fp_to_fp bf16 f8E4M3FN rtne
= cc fp8e5 | fp_to_fp bf16 f8E5M2 rtne
= cd fp16 | extf bf16 f32;truncf f32 f16
= ce bf16
= cf fp32 | extf bf16 f32
= cg fp64 | extf bf16 f32;extf f32 f64
= ch int1 | cmpf.une f32
= ci int8 | fptosi f32 i8
= cj int16 | fptosi f32 i16
= ck int32 | fptosi f32 i32
= cl int64 | fptosi f32 i64
= cm uint8 | fptoui f32 i8
= cn uint16 | fptoui f32 i16
= co uint32 | fptoui f32 i32
= cp uint64 | fptoui f32 i64
= cq fp8e4nv | fp_to_fp f32 f8E4M3FN rtne
= cr fp8e5 | fp_to_fp f32 f8E5M2 rtne
= cs fp16 | truncf f32 f16
= ct bf16 | truncf f32 bf16
= cu fp32
= cv fp64 | extf f32 f64
= cw int1 | cmpf.une f64
= cx int8 | fptosi f64 i8
= cy int16 | fptosi f64 i16
= cz int32 | fptosi f64 i32
= cA int64 | fptosi f64 i64
= cB uint8 | fptoui f64 i8
= cC uint16 | fptoui f64 i16
= cD uint32 | fptoui f64 i32
= cE uint64 | fptoui f64 i64
= cF fp16 | truncf f64 f16
= cG bf16 | truncf f64 bf16
= cH fp32 | truncf f64 f32
= cI fp64
= cJ int1 | ptr_to_int *i32 i64;cmpi.ne i64
= cK int64 | ptr_to_int *i32 i64
= cL uint64 | ptr_to_int *i32 i64
= cM int1 | ptr_to_int *f32 i64;cmpi.ne i64
= cN int64 | ptr_to_int *f32 i64
= cO uint64 | ptr_to_int *f32 i64
= cP fp8e4nv | truncf f32 f8E4M3FN
= cQ fp8e5 | truncf f32 f8E5M2
> int1 aaabacadaeafagahai----ajakalam
> int8 anaoapaqarasatauav----awaxayaz
> int16 aAaBaCaDaEaFaGaHaI----aJaKaLaM
> int32 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int64 a0a1a2a3a4a5a6a7a8----a9babbbc
> uint8 anaobdbebfasbgbhbi----bjbkblbm
> uint16 aAaBaCbnboaFaGbpbq----brbsbtbu
> uint32 aNaOaPaQbvaSaTaUbw----bxbybzbA
> uint64 a0a1a2a3a4a5a6a7a8----bBbCbDbE
> fp8e4nv ------------------bF!!bGbHbI!!
> fp8e5 ------------------!!bJbKbLbM!!
> fp16 bNbObPbQbRbSbTbUbVbWbXbYbZb0b1
> bf16 b2b3b4b5b6b7b8b9cacbcccdcecfcg
> fp32 chcicjckclcmcncocpcqcrcsctcucv
> fp64 cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> *int32 cJ------cK------cL------------
> *fp32 cM------cN------cO------------
> &fp32 ------------------------------
> bool:1 aaaoaCaQa4asaGaUa8cPcQbYcecucI
> bool:0 aaaoaCaQa4asaGaUa8bFbJbYcecucI
> int:0 aaaoaCaQa4asaGaUa8bFbJbYcecucI
> int:1 aaaoaCaQa4asaGaUa8cPcQbYcecucI
> int:-1 aaaoaCaQa4--------cPcQbYcecucI
> int:100 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:200 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:-200 aaaoaCaQa4--------!!!!bYcecucI
> int:40000 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:70000 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:3000000000 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:-3000000000 aaaoaCaQa4--------!!!!bYcecucI
> int:1099511627776 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:9223372036854775808 aa--------asaGaUa8!!!!bYcecucI
> int:18446744073709551616 aa----------------!!!!bYcecucI
> float:0000000000000000 aaaoaCaQa4asaGaUa8bFbJbYcecucI
> float:3fe0000000000000 aa----------------cPcQbYcecucI
> float:bfe0000000000000 aa----------------cPcQbYcecucI
> float:37a16c262777579c aa----------------!!!!bYcecucI
> float:7e37e43c8800759c aa----------------!!cQbYcecucI
> none aa----------------------------
> float:8000000000000000 aaaoaCaQa4asaGaUa8bFbJbYcecucI
> int:2147483647 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:2147483648 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:4294967295 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:4294967296 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:9223372036854775807 aaaoaCaQa4asaGaUa8!!!!bYcecucI
> int:18446744073709551615 aa--------asaGaUa8!!!!bYcecucI
> int:-2147483648 aaaoaCaQa4--------!!!!bYcecucI
> int:-2147483649 aaaoaCaQa4--------!!!!bYcecucI
> int:-9223372036854775808 aaaoaCaQa4--------!!!!bYcecucI
> int:-9223372036854775809 aa----------------!!!!bYcecucI
> float:3810000000000000 aa----------------!!!!bYcecucI
> float:380fffffffffffff aa----------------!!!!bYcecucI
> float:47efffffe0000000 aa----------------!!!!bYcecucI
> float:47efffffe0000001 aa----------------!!!!bYcecucI
> float:7ff0000000000000 aa----------------!!cQbYcecucI
> float:fff0000000000000 aa----------------!!cQbYcecucI
> float:7ff8000000000000 aa----------------!!cQbYcecucI
> float:4000000000000000 aa----------------cPcQbYcecucI
> float:0000000000000001 aa----------------cPcQbYcecucI
# load_other
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int1 | bitcast *i1 *i8;extui i1 i8;load *i8;cmpi.ne i8
= ab int8 | extui i1 i8;load *i8
= ac int16 | extui i1 i16;load *i16
= ad int32 | extui i1 i32;load *i32
= ae int64 | extui i1 i64;load *i64
= af uint8 | extui i1 i8;load *i8
= ag uint16 | extui i1 i16;load *i16
= ah uint32 | extui i1 i32;load *i32
= ai uint64 | extui i1 i64;load *i64
= aj fp16 | uitofp i1 f16;load *f16
= ak bf16 | uitofp i1 bf16;load *bf16
= al fp32 | uitofp i1 f32;load *f32
= am fp64 | uitofp i1 f64;load *f64
= an int1 | bitcast *i1 *i8;load *i8;cmpi.ne i8
= ao int8 | load *i8
= ap int16 | extsi i8 i16;load *i16
= aq int32 | extsi i8 i32;load *i32
= ar int64 | extsi i8 i64;load *i64
= as uint8 | load *i8
= at uint16 | extsi i8 i16;load *i16
= au uint32 | extsi i8 i32;load *i32
= av uint64 | extsi i8 i64;load *i64
= aw fp16 | sitofp i8 f16;load *f16
= ax bf16 | sitofp i8 bf16;load *bf16
= ay fp32 | sitofp i8 f32;load *f32
= az fp64 | sitofp i8 f64;load *f64
= aA int1 | bitcast *i1 *i8;trunci i16 i8;load *i8;cmpi.ne i8
= aB int8 | trunci i16 i8;load *i8
= aC int16 | load *i16
= aD int32 | extsi i16 i32;load *i32
= aE int64 | extsi i16 i64;load *i64
= aF uint8 | trunci i16 i8;load *i8
= aG uint16 | load *i16
= aH uint32 | extsi i16 i32;load *i32
= aI uint64 | extsi i16 i64;load *i64
= aJ fp16 | sitofp i16 f16;load *f16
= aK bf16 | sitofp i16 bf16;load *bf16
= aL fp32 | sitofp i16 f32;load *f32
= aM fp64 | sitofp i16 f64;load *f64
= aN int1 | bitcast *i1 *i8;trunci i32 i8;load *i8;cmpi.ne i8
= aO int8 | trunci i32 i8;load *i8
= aP int16 | trunci i32 i16;load *i16
= aQ int32 | load *i32
= aR int64 | extsi i32 i64;load *i64
= aS uint8 | trunci i32 i8;load *i8
= aT uint16 | trunci i32 i16;load *i16
= aU uint32 | load *i32
= aV uint64 | extsi i32 i64;load *i64
= aW fp16 | sitofp i32 f16;load *f16
= aX bf16 | sitofp i32 bf16;load *bf16
= aY fp32 | sitofp i32 f32;load *f32
= aZ fp64 | sitofp i32 f64;load *f64
= a0 int1 | bitcast *i1 *i8;trunci i64 i8;load *i8;cmpi.ne i8
= a1 int8 | trunci i64 i8;load *i8
= a2 int16 | trunci i64 i16;load *i16
= a3 int32 | trunci i64 i32;load *i32
= a4 int64 | load *i64
= a5 uint8 | trunci i64 i8;load *i8
= a6 uint16 | trunci i64 i16;load *i16
= a7 uint32 | trunci i64 i32;load *i32
= a8 uint64 | load *i64
= a9 fp16 | sitofp i64 f16;load *f16
= ba bf16 | sitofp i64 bf16;load *bf16
= bb fp32 | sitofp i64 f32;load *f32
= bc fp64 | sitofp i64 f64;load *f64
= bd int16 | extui i8 i16;load *i16
= be int32 | extui i8 i32;load *i32
= bf int64 | extui i8 i64;load *i64
= bg uint16 | extui i8 i16;load *i16
= bh uint32 | extui i8 i32;load *i32
= bi uint64 | extui i8 i64;load *i64
= bj fp16 | uitofp i8 f16;load *f16
= bk bf16 | uitofp i8 bf16;load *bf16
= bl fp32 | uitofp i8 f32;load *f32
= bm fp64 | uitofp i8 f64;load *f64
= bn int32 | extui i16 i32;load *i32
= bo int64 | extui i16 i64;load *i64
= bp uint32 | extui i16 i32;load *i32
= bq uint64 | extui i16 i64;load *i64
= br fp16 | uitofp i16 f16;load *f16
= bs bf16 | uitofp i16 bf16;load *bf16
= bt fp32 | uitofp i16 f32;load *f32
= bu fp64 | uitofp i16 f64;load *f64
= bv int64 | extui i32 i64;load *i64
= bw uint64 | extui i32 i64;load *i64
= bx fp16 | uitofp i32 f16;load *f16
= by bf16 | uitofp i32 bf16;load *bf16
= bz fp32 | uitofp i32 f32;load *f32
= bA fp64 | uitofp i32 f64;load *f64
= bB fp16 | uitofp i64 f16;load *f16
= bC bf16 | uitofp i64 bf16;load *bf16
= bD fp32 | uitofp i64 f32;load *f32
= bE fp64 | uitofp i64 f64;load *f64
= bF fp8e4nv | load *f8E4M3FN
= bG fp16 | fp_to_fp f8E4M3FN f16;load *f16
= bH bf16 | fp_to_fp f8E4M3FN bf16;load *bf16
= bI fp32 | fp_to_fp f8E4M3FN f32;load *f32
= bJ fp8e5 | load *f8E5M2
= bK fp16 | fp_to_fp f8E5M2 f16;load *f16
= bL bf16 | fp_to_fp f8E5M2 bf16;load *bf16
= bM fp32 | fp_to_fp f8E5M2 f32;load *f32
= bN int1 | bitcast *i1 *i8;extf f16 f32;fptosi f32 i8;load *i8;cmpi.ne i8
= bO int8 | extf f16 f32;fptosi f32 i8;load *i8
= bP int16 | extf f16 f32;fptosi f32 i16;load *i16
= bQ int32 | extf f16 f32;fptosi f32 i32;load *i32
= bR int64 | extf f16 f32;fptosi f32 i64;load *i64
= bS uint8 | extf f16 f32;fptoui f32 i8;load *i8
= bT uint16 | extf f16 f32;fptoui f32 i16;load *i16
= bU uint32 | extf f16 f32;fptoui f32 i32;load *i32
= bV uint64 | extf f16 f32;fptoui f32 i64;load *i64
= bW fp8e4nv | fp_to_fp f16 f8E4M3FN rtne;load *f8E4M3FN
= bX fp8e5 | fp_to_fp f16 f8E5M2 rtne;load *f8E5M2
= bY fp16 | load *f16
= bZ bf16 | extf f16 f32;truncf f32 bf16;load *bf16
= b0 fp32 | extf f16 f32;load *f32
= b1 fp64 | extf f16 f32;extf f32 f64;load *f64
= b2 int1 | bitcast *i1 *i8;extf bf16 f32;fptosi f32 i8;load *i8;cmpi.ne i8
= b3 int8 | extf bf16 f32;fptosi f32 i8;load *i8
= b4 int16 | extf bf16 f32;fptosi f32 i16;load *i16
= b5 int32 | extf bf16 f32;fptosi f32 i32;load *i32
= b6 int64 | extf bf16 f32;fptosi f32 i64;load *i64
= b7 uint8 | extf bf16 f32;fptoui f32 i8;load *i8
= b8 uint16 | extf bf16 f32;fptoui f32 i16;load *i16
= b9 uint32 | extf bf16 f32;fptoui f32 i32;load *i32
= ca uint64 | extf bf16 f32;fptoui f32 i64;load *i64
= cb fp8e4nv | fp_to_fp bf16 f8E4M3FN rtne;load *f8E4M3FN
= cc fp8e5 | fp_to_fp bf16 f8E5M2 rtne;load *f8E5M2
= cd fp16 | extf bf16 f32;truncf f32 f16;load *f16
= ce bf16 | load *bf16
= cf fp32 | extf bf16 f32;load *f32
= cg fp64 | extf bf16 f32;extf f32 f64;load *f64
= ch int1 | bitcast *i1 *i8;fptosi f32 i8;load *i8;cmpi.ne i8
= ci int8 | fptosi f32 i8;load *i8
= cj int16 | fptosi f32 i16;load *i16
= ck int32 | fptosi f32 i32;load *i32
= cl int64 | fptosi f32 i64;load *i64
= cm uint8 | fptoui f32 i8;load *i8
= cn uint16 | fptoui f32 i16;load *i16
= co uint32 | fptoui f32 i32;load *i32
= cp uint64 | fptoui f32 i64;load *i64
= cq fp8e4nv | fp_to_fp f32 f8E4M3FN rtne;load *f8E4M3FN
= cr fp8e5 | fp_to_fp f32 f8E5M2 rtne;load *f8E5M2
= cs fp16 | truncf f32 f16;load *f16
= ct bf16 | truncf f32 bf16;load *bf16
= cu fp32 | load *f32
= cv fp64 | extf f32 f64;load *f64
= cw int1 | bitcast *i1 *i8;fptosi f64 i8;load *i8;cmpi.ne i8
= cx int8 | fptosi f64 i8;load *i8
= cy int16 | fptosi f64 i16;load *i16
= cz int32 | fptosi f64 i32;load *i32
= cA int64 | fptosi f64 i64;load *i64
= cB uint8 | fptoui f64 i8;load *i8
= cC uint16 | fptoui f64 i16;load *i16
= cD uint32 | fptoui f64 i32;load *i32
= cE uint64 | fptoui f64 i64;load *i64
= cF fp16 | truncf f64 f16;load *f16
= cG bf16 | truncf f64 bf16;load *bf16
= cH fp32 | truncf f64 f32;load *f32
= cI fp64 | load *f64
= cJ int64 | ptr_to_int *i32 i64;load *i64
= cK uint64 | ptr_to_int *i32 i64;load *i64
= cL int64 | ptr_to_int *f32 i64;load *i64
= cM uint64 | ptr_to_int *f32 i64;load *i64
> int1 aaabacadaeafagahai----ajakalam
> int8 anaoapaqarasatauav----awaxayaz
> int16 aAaBaCaDaEaFaGaHaI----aJaKaLaM
> int32 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int64 a0a1a2a3a4a5a6a7a8----a9babbbc
> uint8 anaobdbebfasbgbhbi----bjbkblbm
> uint16 aAaBaCbnboaFaGbpbq----brbsbtbu
> uint32 aNaOaPaQbvaSaTaUbw----bxbybzbA
> uint64 a0a1a2a3a4a5a6a7a8----bBbCbDbE
> fp8e4nv ------------------bF!!bGbHbI!!
> fp8e5 ------------------!!bJbKbLbM!!
> fp16 bNbObPbQbRbSbTbUbVbWbXbYbZb0b1
> bf16 b2b3b4b5b6b7b8b9cacbcccdcecfcg
> fp32 chcicjckclcmcncocpcqcrcsctcucv
> fp64 cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> *int32 --------cJ------cK------------
> *fp32 --------cL------cM------------
> &fp32 ------------------------------
> bool:1 aaabacadaeafagahai----ajakalam
> bool:0 aaabacadaeafagahai----ajakalam
> int:0 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:1 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:-1 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:100 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:200 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:-200 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:40000 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:70000 aNaOaPaQaRaSaTaUaV----aWaXaYaZ
> int:3000000000 aNaOaPaQbvaSaTaUbw----bxbybzbA
> int:-3000000000 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:1099511627776 a0a1a2a3a4a5a6a7a8----a9babbbc
> int:9223372036854775808 a0a1a2a3a4a5a6a7a8----bBbCbDbE
> int:18446744073709551616 ------------------------------
> float:0000000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:3fe0000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:bfe0000000000000 chcicjckclcmcncocpcqcrcsctcucv
> float:37a16c262777579c cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> float:7e37e43c8800759c cwcxcyczcAcBcCcDcE!!!!cFcGcHcI
> none anaoaCaQa4asaGaUa8bFbJbYcecucI
# load_mask
| value
= a fp32 | load *f32
> int1 a
> int8 -
> int16 -
> int32 -
> int64 -
> uint8 -
> uint16 -
> uint32 -
> uint64 -
> fp8e4nv -
> fp8e5 -
> fp16 -
> bf16 -
> fp32 -
> fp64 -
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 a
> bool:0 a
> int:0 -
> int:1 -
> int:-1 -
> int:100 -
> int:200 -
> int:-200 -
> int:40000 -
> int:70000 -
> int:3000000000 -
> int:-3000000000 -
> int:1099511627776 -
> int:9223372036854775808 -
> int:18446744073709551616 -
> float:0000000000000000 -
> float:3fe0000000000000 -
> float:bfe0000000000000 -
> float:37a16c262777579c -
> float:7e37e43c8800759c -
> none -
# load
| value
= a int1 | bitcast *i1 *i8;load *i8;cmpi.ne i8
= b int8 | load *i8
= c int16 | load *i16
= d int32 | load *i32
= e int64 | load *i64
= f uint8 | load *i8
= g uint16 | load *i16
= h uint32 | load *i32
= i uint64 | load *i64
= j fp8e4nv | load *f8E4M3FN
= k fp8e5 | load *f8E5M2
= l fp16 | load *f16
= m bf16 | load *bf16
= n fp32 | load *f32
= o fp64 | load *f64
= p int8 | load *tensor<16x32xi8>
= q int16 | load *tensor<16x32xi16>
= r int32 | load *tensor<16x32xi32>
= s int64 | load *tensor<16x32xi64>
= t uint8 | load *tensor<16x32xi8>
= u uint16 | load *tensor<16x32xi16>
= v uint32 | load *tensor<16x32xi32>
= w uint64 | load *tensor<16x32xi64>
= x fp8e4nv | load *tensor<16x32xf8E4M3FN>
= y fp8e5 | load *tensor<16x32xf8E5M2>
= z fp16 | load *tensor<16x32xf16>
= A bf16 | load *tensor<16x32xbf16>
= B fp32 | load *tensor<16x32xf32>
= C fp64 | load *tensor<16x32xf64>
> *int1 a
> *int8 b
> *int16 c
> *int32 d
> *int64 e
> *uint8 f
> *uint16 g
> *uint32 h
> *uint64 i
> *fp8e4nv j
> *fp8e5 k
> *fp16 l
> *bf16 m
> *fp32 n
> *fp64 o
> &int1 p
> &int8 p
> &int16 q
> &int32 r
> &int64 s
> &uint8 t
> &uint16 u
> &uint32 v
> &uint64 w
> &fp8e4nv x
> &fp8e5 y
> &fp16 z
> &bf16 A
> &fp32 B
> &fp64 C
> int32 -
> int:1 -
# store
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa void | bitcast *i1 *i8;extui i1 i8;store *i8
= ab void | extui i1 i8;store *i8
= ac void | extui i1 i16;store *i16
= ad void | extui i1 i32;store *i32
= ae void | extui i1 i64;store *i64
= af void | uitofp i1 f16;store *f16
= ag void | uitofp i1 bf16;store *bf16
= ah void | uitofp i1 f32;store *f32
= ai void | uitofp i1 f64;store *f64
= aj void | bitcast *i1 *i8;store *i8
= ak void | store *i8
= al void | extsi i8 i16;store *i16
= am void | extsi i8 i32;store *i32
= an void | extsi i8 i64;store *i64
= ao void | sitofp i8 f16;store *f16
= ap void | sitofp i8 bf16;store *bf16
= aq void | sitofp i8 f32;store *f32
= ar void | sitofp i8 f64;store *f64
= as void | bitcast *i1 *i8;trunci i16 i8;store *i8
= at void | trunci i16 i8;store *i8
= au void | store *i16
= av void | extsi i16 i32;store *i32
= aw void | extsi i16 i64;store *i64
= ax void | sitofp i16 f16;store *f16
= ay void | sitofp i16 bf16;store *bf16
= az void | sitofp i16 f32;store *f32
= aA void | sitofp i16 f64;store *f64
= aB void | bitcast *i1 *i8;trunci i32 i8;store *i8
= aC void | trunci i32 i8;store *i8
= aD void | trunci i32 i16;store *i16
= aE void | store *i32
= aF void | extsi i32 i64;store *i64
= aG void | sitofp i32 f16;store *f16
= aH void | sitofp i32 bf16;store *bf16
= aI void | sitofp i32 f32;store *f32
= aJ void | sitofp i32 f64;store *f64
= aK void | bitcast *i1 *i8;trunci i64 i8;store *i8
= aL void | trunci i64 i8;store *i8
= aM void | trunci i64 i16;store *i16
= aN void | trunci i64 i32;store *i32
= aO void | store *i64
= aP void | sitofp i64 f16;store *f16
= aQ void | sitofp i64 bf16;store *bf16
= aR void | sitofp i64 f32;store *f32
= aS void | sitofp i64 f64;store *f64
= aT void | extui i8 i16;store *i16
= aU void | extui i8 i32;store *i32
= aV void | extui i8 i64;store *i64
= aW void | uitofp i8 f16;store *f16
= aX void | uitofp i8 bf16;store *bf16
= aY void | uitofp i8 f32;store *f32
= aZ void | uitofp i8 f64;store *f64
= a0 void | extui i16 i32;store *i32
= a1 void | extui i16 i64;store *i64
= a2 void | uitofp i16 f16;store *f16
= a3 void | uitofp i16 bf16;store *bf16
= a4 void | uitofp i16 f32;store *f32
= a5 void | uitofp i16 f64;store *f64
= a6 void | extui i32 i64;store *i64
= a7 void | uitofp i32 f16;store *f16
= a8 void | uitofp i32 bf16;store *bf16
= a9 void | uitofp i32 f32;store *f32
= ba void | uitofp i32 f64;store *f64
= bb void | uitofp i64 f16;store *f16
= bc void | uitofp i64 bf16;store *bf16
= bd void | uitofp i64 f32;store *f32
= be void | uitofp i64 f64;store *f64
= bf void | store *f8E4M3FN
= bg void | fp_to_fp f8E4M3FN f16;store *f16
= bh void | fp_to_fp f8E4M3FN bf16;store *bf16
= bi void | fp_to_fp f8E4M3FN f32;store *f32
= bj void | store *f8E5M2
= bk void | fp_to_fp f8E5M2 f16;store *f16
= bl void | fp_to_fp f8E5M2 bf16;store *bf16
= bm void | fp_to_fp f8E5M2 f32;store *f32
= bn void | bitcast *i1 *i8;extf f16 f32;fptosi f32 i8;store *i8
= bo void | extf f16 f32;fptosi f32 i8;store *i8
= bp void | extf f16 f32;fptosi f32 i16;store *i16
= bq void | extf f16 f32;fptosi f32 i32;store *i32
= br void | extf f16 f32;fptosi f32 i64;store *i64
= bs void | extf f16 f32;fptoui f32 i8;store *i8
= bt void | extf f16 f32;fptoui f32 i16;store *i16
= bu void | extf f16 f32;fptoui f32 i32;store *i32
= bv void | extf f16 f32;fptoui f32 i64;store *i64
= bw void | fp_to_fp f16 f8E4M3FN rtne;store *f8E4M3FN
= bx void | fp_to_fp f16 f8E5M2 rtne;store *f8E5M2
= by void | store *f16
= bz void | extf f16 f32;truncf f32 bf16;store *bf16
= bA void | extf f16 f32;store *f32
= bB void | extf f16 f32;extf f32 f64;store *f64
= bC void | bitcast *i1 *i8;extf bf16 f32;fptosi f32 i8;store *i8
= bD void | extf bf16 f32;fptosi f32 i8;store *i8
= bE void | extf bf16 f32;fptosi f32 i16;store *i16
= bF void | extf bf16 f32;fptosi f32 i32;store *i32
= bG void | extf bf16 f32;fptosi f32 i64;store *i64
= bH void | extf bf16 f32;fptoui f32 i8;store *i8
= bI void | extf bf16 f32;fptoui f32 i16;store *i16
= bJ void | extf bf16 f32;fptoui f32 i32;store *i32
= bK void | extf bf16 f32;fptoui f32 i64;store *i64
= bL void | fp_to_fp bf16 f8E4M3FN rtne;store *f8E4M3FN
= bM void | fp_to_fp bf16 f8E5M2 rtne;store *f8E5M2
= bN void | extf bf16 f32;truncf f32 f16;store *f16
= bO void | store *bf16
= bP void | extf bf16 f32;store *f32
= bQ void | extf bf16 f32;extf f32 f64;store *f64
= bR void | bitcast *i1 *i8;fptosi f32 i8;store *i8
= bS void | fptosi f32 i8;store *i8
= bT void | fptosi f32 i16;store *i16
= bU void | fptosi f32 i32;store *i32
= bV void | fptosi f32 i64;store *i64
= bW void | fptoui f32 i8;store *i8
= bX void | fptoui f32 i16;store *i16
= bY void | fptoui f32 i32;store *i32
= bZ void | fptoui f32 i64;store *i64
= b0 void | fp_to_fp f32 f8E4M3FN rtne;store *f8E4M3FN
= b1 void | fp_to_fp f32 f8E5M2 rtne;store *f8E5M2
= b2 void | truncf f32 f16;store *f16
= b3 void | truncf f32 bf16;store *bf16
= b4 void | store *f32
= b5 void | extf f32 f64;store *f64
= b6 void | bitcast *i1 *i8;fptosi f64 i8;store *i8
= b7 void | fptosi f64 i8;store *i8
= b8 void | fptosi f64 i16;store *i16
= b9 void | fptosi f64 i32;store *i32
= ca void | fptosi f64 i64;store *i64
= cb void | fptoui f64 i8;store *i8
= cc void | fptoui f64 i16;store *i16
= cd void | fptoui f64 i32;store *i32
= ce void | fptoui f64 i64;store *i64
= cf void | truncf f64 f16;store *f16
= cg void | truncf f64 bf16;store *bf16
= ch void | truncf f64 f32;store *f32
= ci void | store *f64
= cj void | ptr_to_int *i32 i64;store *i64
= ck void | ptr_to_int *f32 i64;store *i64
> int1 aaabacadaeabacadae----afagahai
> int8 ajakalamanakalaman----aoapaqar
> int16 asatauavawatauavaw----axayazaA
> int32 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int64 aKaLaMaNaOaLaMaNaO----aPaQaRaS
> uint8 ajakaTaUaVakaTaUaV----aWaXaYaZ
> uint16 asataua0a1ataua0a1----a2a3a4a5
> uint32 aBaCaDaEa6aCaDaEa6----a7a8a9ba
> uint64 aKaLaMaNaOaLaMaNaO----bbbcbdbe
> fp8e4nv ------------------bf!!bgbhbi!!
> fp8e5 ------------------!!bjbkblbm!!
> fp16 bnbobpbqbrbsbtbubvbwbxbybzbAbB
> bf16 bCbDbEbFbGbHbIbJbKbLbMbNbObPbQ
> fp32 bRbSbTbUbVbWbXbYbZb0b1b2b3b4b5
> fp64 b6b7b8b9cacbcccdce!!!!cfcgchci
> *int32 --------cj------cj------------
> *fp32 --------ck------ck------------
> &fp32 ------------------------------
> bool:1 aaabacadaeabacadae----afagahai
> bool:0 aaabacadaeabacadae----afagahai
> int:0 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:1 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:-1 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:100 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:200 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:-200 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:40000 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:70000 aBaCaDaEaFaCaDaEaF----aGaHaIaJ
> int:3000000000 aBaCaDaEa6aCaDaEa6----a7a8a9ba
> int:-3000000000 aKaLaMaNaOaLaMaNaO----aPaQaRaS
> int:1099511627776 aKaLaMaNaOaLaMaNaO----aPaQaRaS
> int:9223372036854775808 aKaLaMaNaOaLaMaNaO----bbbcbdbe
> int:18446744073709551616 ------------------------------
> float:0000000000000000 bRbSbTbUbVbWbXbYbZb0b1b2b3b4b5
> float:3fe0000000000000 bRbSbTbUbVbWbXbYbZb0b1b2b3b4b5
> float:bfe0000000000000 bRbSbTbUbVbWbXbYbZb0b1b2b3b4b5
> float:37a16c262777579c b6b7b8b9cacbcccdce!!!!cfcgchci
> float:7e37e43c8800759c b6b7b8b9cacbcccdce!!!!cfcgchci
> none ------------------------------
# store_mask
| value
= a void | store *f32
> int1 a
> int8 -
> int16 -
> int32 -
> int64 -
> uint8 -
> uint16 -
> uint32 -
> uint64 -
> fp8e4nv -
> fp8e5 -
> fp16 -
> bf16 -
> fp32 -
> fp64 -
> *int32 -
> *fp32 -
> &fp32 -
> bool:1 a
> bool:0 a
> int:0 -
> int:1 -
> int:-1 -
> int:100 -
> int:200 -
> int:-200 -
> int:40000 -
> int:70000 -
> int:3000000000 -
> int:-3000000000 -
> int:1099511627776 -
> int:9223372036854775808 -
> int:18446744073709551616 -
> float:0000000000000000 -
> float:3fe0000000000000 -
> float:bfe0000000000000 -
> float:37a16c262777579c -
> float:7e37e43c8800759c -
> none a
# store_block
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a void | store *tensor<16x32xi8>
= b void | store *tensor<16x32xi16>
= c void | store *tensor<16x32xi32>
= d void | store *tensor<16x32xi64>
= e void | store *tensor<16x32xf8E4M3FN>
= f void | store *tensor<16x32xf8E5M2>
= g void | store *tensor<16x32xf16>
= h void | store *tensor<16x32xbf16>
= i void | store *tensor<16x32xf32>
= j void | store *tensor<16x32xf64>
> int1 ---------------
> int8 aa-------------
> int16 --b------------
> int32 ---c-----------
> int64 ----d----------
> uint8 -----a---------
> uint16 ------b--------
> uint32 -------c-------
> uint64 --------d------
> fp8e4nv ---------e-----
> fp8e5 ----------f----
> fp16 -----------g---
> bf16 ------------h--
> fp32 -------------i-
> fp64 --------------j
> *int32 ---------------
> *fp32 ---------------
> &fp32 ---------------
> bool:1 ---------------
> bool:0 ---------------
> int:0 ---c-----------
> int:1 ---c-----------
> int:-1 ---c-----------
> int:100 ---c-----------
> int:200 ---c-----------
> int:-200 ---c-----------
> int:40000 ---c-----------
> int:70000 ---c-----------
> int:3000000000 -------c-------
> int:-3000000000 ----d----------
> int:1099511627776 ----d----------
> int:9223372036854775808 --------d------
> int:18446744073709551616 ---------------
> float:0000000000000000 -------------i-
> float:3fe0000000000000 -------------i-
> float:bfe0000000000000 -------------i-
> float:37a16c262777579c --------------j
> float:7e37e43c8800759c --------------j
> none ---------------
# atomic_mask
| atomic_add,int1,scalar atomic_add,int1,tensor4 atomic_add,int1,tensor1 atomic_add,int8,scalar atomic_add,int8,tensor4 atomic_add,int8,tensor1 atomic_add,int16,scalar atomic_add,int16,tensor4 atomic_add,int16,tensor1 atomic_add,int32,scalar atomic_add,int32,tensor4 atomic_add,int32,tensor1 atomic_add,int64,scalar atomic_add,int64,tensor4 atomic_add,int64,tensor1 atomic_add,uint8,scalar atomic_add,uint8,tensor4 atomic_add,uint8,tensor1 atomic_add,uint16,scalar atomic_add,uint16,tensor4 atomic_add,uint16,tensor1 atomic_add,uint32,scalar atomic_add,uint32,tensor4 atomic_add,uint32,tensor1 atomic_add,uint64,scalar atomic_add,uint64,tensor4 atomic_add,uint64,tensor1 atomic_add,fp8e4nv,scalar atomic_add,fp8e4nv,tensor4 atomic_add,fp8e4nv,tensor1 atomic_add,fp8e5,scalar atomic_add,fp8e5,tensor4 atomic_add,fp8e5,tensor1 atomic_add,fp16,scalar atomic_add,fp16,tensor4 atomic_add,fp16,tensor1 atomic_add,bf16,scalar atomic_add,bf16,tensor4 atomic_add,bf16,tensor1 atomic_add,fp32,scalar atomic_add,fp32,tensor4 atomic_add,fp32,tensor1 atomic_add,fp64,scalar atomic_add,fp64,tensor4 atomic_add,fp64,tensor1 atomic_max,int1,scalar atomic_max,int1,tensor4 atomic_max,int1,tensor1 atomic_max,int8,scalar atomic_max,int8,tensor4 atomic_max,int8,tensor1 atomic_max,int16,scalar atomic_max,int16,tensor4 atomic_max,int16,tensor1 atomic_max,int32,scalar atomic_max,int32,tensor4 atomic_max,int32,tensor1 atomic_max,int64,scalar atomic_max,int64,tensor4 atomic_max,int64,tensor1 atomic_max,uint8,scalar atomic_max,uint8,tensor4 atomic_max,uint8,tensor1 atomic_max,uint16,scalar atomic_max,uint16,tensor4 atomic_max,uint16,tensor1 atomic_max,uint32,scalar atomic_max,uint32,tensor4 atomic_max,uint32,tensor1 atomic_max,uint64,scalar atomic_max,uint64,tensor4 atomic_max,uint64,tensor1 atomic_max,fp8e4nv,scalar atomic_max,fp8e4nv,tensor4 atomic_max,fp8e4nv,tensor1 atomic_max,fp8e5,scalar atomic_max,fp8e5,tensor4 atomic_max,fp8e5,tensor1 atomic_max,fp16,scalar atomic_max,fp16,tensor4 atomic_max,fp16,tensor1 atomic_max,bf16,scalar atomic_max,bf16,tensor4 atomic_max,bf16,tensor1 atomic_max,fp32,scalar atomic_max,fp32,tensor4 atomic_max,fp32,tensor1 atomic_max,fp64,scalar atomic_max,fp64,tensor4 atomic_max,fp64,tensor1 atomic_min,int1,scalar atomic_min,int1,tensor4 atomic_min,int1,tensor1 atomic_min,int8,scalar atomic_min,int8,tensor4 atomic_min,int8,tensor1 atomic_min,int16,scalar atomic_min,int16,tensor4 atomic_min,int16,tensor1 atomic_min,int32,scalar atomic_min,int32,tensor4 atomic_min,int32,tensor1 atomic_min,int64,scalar atomic_min,int64,tensor4 atomic_min,int64,tensor1 atomic_min,uint8,scalar atomic_min,uint8,tensor4 atomic_min,uint8,tensor1 atomic_min,uint16,scalar atomic_min,uint16,tensor4 atomic_min,uint16,tensor1 atomic_min,uint32,scalar atomic_min,uint32,tensor4 atomic_min,uint32,tensor1 atomic_min,uint64,scalar atomic_min,uint64,tensor4 atomic_min,uint64,tensor1 atomic_min,fp8e4nv,scalar atomic_min,fp8e4nv,tensor4 atomic_min,fp8e4nv,tensor1 atomic_min,fp8e5,scalar atomic_min,fp8e5,tensor4 atomic_min,fp8e5,tensor1 atomic_min,fp16,scalar atomic_min,fp16,tensor4 atomic_min,fp16,tensor1 atomic_min,bf16,scalar atomic_min,bf16,tensor4 atomic_min,bf16,tensor1 atomic_min,fp32,scalar atomic_min,fp32,tensor4 atomic_min,fp32,tensor1 atomic_min,fp64,scalar atomic_min,fp64,tensor4 atomic_min,fp64,tensor1 atomic_and,int1,scalar atomic_and,int1,tensor4 atomic_and,int1,tensor1 atomic_and,int8,scalar atomic_and,int8,tensor4 atomic_and,int8,tensor1 atomic_and,int16,scalar atomic_and,int16,tensor4 atomic_and,int16,tensor1 atomic_and,int32,scalar atomic_and,int32,tensor4 atomic_and,int32,tensor1 atomic_and,int64,scalar atomic_and,int64,tensor4 atomic_and,int64,tensor1 atomic_and,uint8,scalar atomic_and,uint8,tensor4 atomic_and,uint8,tensor1 atomic_and,uint16,scalar atomic_and,uint16,tensor4 atomic_and,uint16,tensor1 atomic_and,uint32,scalar atomic_and,uint32,tensor4 atomic_and,uint32,tensor1 atomic_and,uint64,scalar atomic_and,uint64,tensor4 atomic_and,uint64,tensor1 atomic_and,fp8e4nv,scalar atomic_and,fp8e4nv,tensor4 atomic_and,fp8e4nv,tensor1 atomic_and,fp8e5,scalar atomic_and,fp8e5,tensor4 atomic_and,fp8e5,tensor1 atomic_and,fp16,scalar atomic_and,fp16,tensor4 atomic_and,fp16,tensor1 atomic_and,bf16,scalar atomic_and,bf16,tensor4 atomic_and,bf16,tensor1 atomic_and,fp32,scalar atomic_and,fp32,tensor4 atomic_and,fp32,tensor1 atomic_and,fp64,scalar atomic_and,fp64,tensor4 atomic_and,fp64,tensor1 atomic_or,int1,scalar atomic_or,int1,tensor4 atomic_or,int1,tensor1 atomic_or,int8,scalar atomic_or,int8,tensor4 atomic_or,int8,tensor1 atomic_or,int16,scalar atomic_or,int16,tensor4 atomic_or,int16,tensor1 atomic_or,int32,scalar atomic_or,int32,tensor4 atomic_or,int32,tensor1 atomic_or,int64,scalar atomic_or,int64,tensor4 atomic_or,int64,tensor1 atomic_or,uint8,scalar atomic_or,uint8,tensor4 atomic_or,uint8,tensor1 atomic_or,uint16,scalar atomic_or,uint16,tensor4 atomic_or,uint16,tensor1 atomic_or,uint32,scalar atomic_or,uint32,tensor4 atomic_or,uint32,tensor1 atomic_or,uint64,scalar atomic_or,uint64,tensor4 atomic_or,uint64,tensor1 atomic_or,fp8e4nv,scalar atomic_or,fp8e4nv,tensor4 atomic_or,fp8e4nv,tensor1 atomic_or,fp8e5,scalar atomic_or,fp8e5,tensor4 atomic_or,fp8e5,tensor1 atomic_or,fp16,scalar atomic_or,fp16,tensor4 atomic_or,fp16,tensor1 atomic_or,bf16,scalar atomic_or,bf16,tensor4 atomic_or,bf16,tensor1 atomic_or,fp32,scalar atomic_or,fp32,tensor4 atomic_or,fp32,tensor1 atomic_or,fp64,scalar atomic_or,fp64,tensor4 atomic_or,fp64,tensor1 atomic_xor,int1,scalar atomic_xor,int1,tensor4 atomic_xor,int1,tensor1 atomic_xor,int8,scalar atomic_xor,int8,tensor4 atomic_xor,int8,tensor1 atomic_xor,int16,scalar atomic_xor,int16,tensor4 atomic_xor,int16,tensor1 atomic_xor,int32,scalar atomic_xor,int32,tensor4 atomic_xor,int32,tensor1 atomic_xor,int64,scalar atomic_xor,int64,tensor4 atomic_xor,int64,tensor1 atomic_xor,uint8,scalar atomic_xor,uint8,tensor4 atomic_xor,uint8,tensor1 atomic_xor,uint16,scalar atomic_xor,uint16,tensor4 atomic_xor,uint16,tensor1 atomic_xor,uint32,scalar atomic_xor,uint32,tensor4 atomic_xor,uint32,tensor1 atomic_xor,uint64,scalar atomic_xor,uint64,tensor4 atomic_xor,uint64,tensor1 atomic_xor,fp8e4nv,scalar atomic_xor,fp8e4nv,tensor4 atomic_xor,fp8e4nv,tensor1 atomic_xor,fp8e5,scalar atomic_xor,fp8e5,tensor4 atomic_xor,fp8e5,tensor1 atomic_xor,fp16,scalar atomic_xor,fp16,tensor4 atomic_xor,fp16,tensor1 atomic_xor,bf16,scalar atomic_xor,bf16,tensor4 atomic_xor,bf16,tensor1 atomic_xor,fp32,scalar atomic_xor,fp32,tensor4 atomic_xor,fp32,tensor1 atomic_xor,fp64,scalar atomic_xor,fp64,tensor4 atomic_xor,fp64,tensor1 atomic_xchg,int1,scalar atomic_xchg,int1,tensor4 atomic_xchg,int1,tensor1 atomic_xchg,int8,scalar atomic_xchg,int8,tensor4 atomic_xchg,int8,tensor1 atomic_xchg,int16,scalar atomic_xchg,int16,tensor4 atomic_xchg,int16,tensor1 atomic_xchg,int32,scalar atomic_xchg,int32,tensor4 atomic_xchg,int32,tensor1 atomic_xchg,int64,scalar atomic_xchg,int64,tensor4 atomic_xchg,int64,tensor1 atomic_xchg,uint8,scalar atomic_xchg,uint8,tensor4 atomic_xchg,uint8,tensor1 atomic_xchg,uint16,scalar atomic_xchg,uint16,tensor4 atomic_xchg,uint16,tensor1 atomic_xchg,uint32,scalar atomic_xchg,uint32,tensor4 atomic_xchg,uint32,tensor1 atomic_xchg,uint64,scalar atomic_xchg,uint64,tensor4 atomic_xchg,uint64,tensor1 atomic_xchg,fp8e4nv,scalar atomic_xchg,fp8e4nv,tensor4 atomic_xchg,fp8e4nv,tensor1 atomic_xchg,fp8e5,scalar atomic_xchg,fp8e5,tensor4 atomic_xchg,fp8e5,tensor1 atomic_xchg,fp16,scalar atomic_xchg,fp16,tensor4 atomic_xchg,fp16,tensor1 atomic_xchg,bf16,scalar atomic_xchg,bf16,tensor4 atomic_xchg,bf16,tensor1 atomic_xchg,fp32,scalar atomic_xchg,fp32,tensor4 atomic_xchg,fp32,tensor1 atomic_xchg,fp64,scalar atomic_xchg,fp64,tensor4 atomic_xchg,fp64,tensor1
= a int32
= b int64
= c uint32
= d uint64
= e fp16
= f bf16
= g fp32
= h fp64
> int1 ---------aaabbb------cccddd------eeefffggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh
> int8 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int16 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int64 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> uint8 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> uint16 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> uint32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> uint64 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> fp8e4nv ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> fp8e5 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> fp16 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> bf16 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> fp32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> fp64 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> *int32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> *fp32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> &fp32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> bool:1 ------------------------------------------------------------------------------------g--h-----------------------------------------g--h--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> bool:0 ------------------------------------------------------------------------------------g--h-----------------------------------------g--h--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:0 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:1 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:-1 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:100 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:200 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:-200 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:40000 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:70000 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:3000000000 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:-3000000000 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:1099511627776 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:9223372036854775808 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:18446744073709551616 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> float:0000000000000000 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> float:3fe0000000000000 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> float:bfe0000000000000 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> float:37a16c262777579c ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> float:7e37e43c8800759c ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> none ---------aaabbb------cccddd------eeefffggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh---------aaabbb------cccddd------------ggghhh
> str: ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> str:ab ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> str:b ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> dtype ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> dtype:int32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int:1,int:2 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> () ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
> int32,fp32 ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# atomic_add
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int32 | extui i1 i32
= ab int64 | extui i1 i64
= ac uint32 | extui i1 i32
= ad uint64 | extui i1 i64
= ae fp16 | uitofp i1 f16
= af bf16 | uitofp i1 bf16
= ag fp32 | uitofp i1 f32
= ah fp64 | uitofp i1 f64
= ai int32 | extsi i8 i32
= aj int64 | extsi i8 i64
= ak uint32 | extsi i8 i32
= al uint64 | extsi i8 i64
= am fp16 | sitofp i8 f16
= an bf16 | sitofp i8 bf16
= ao fp32 | sitofp i8 f32
= ap fp64 | sitofp i8 f64
= aq int32 | extsi i16 i32
= ar int64 | extsi i16 i64
= as uint32 | extsi i16 i32
= at uint64 | extsi i16 i64
= au fp16 | sitofp i16 f16
= av bf16 | sitofp i16 bf16
= aw fp32 | sitofp i16 f32
= ax fp64 | sitofp i16 f64
= ay int32
= az int64 | extsi i32 i64
= aA uint32
= aB uint64 | extsi i32 i64
= aC fp16 | sitofp i32 f16
= aD bf16 | sitofp i32 bf16
= aE fp32 | sitofp i32 f32
= aF fp64 | sitofp i32 f64
= aG int32 | trunci i64 i32
= aH int64
= aI uint32 | trunci i64 i32
= aJ uint64
= aK fp16 | sitofp i64 f16
= aL bf16 | sitofp i64 bf16
= aM fp32 | sitofp i64 f32
= aN fp64 | sitofp i64 f64
= aO int32 | extui i8 i32
= aP int64 | extui i8 i64
= aQ uint32 | extui i8 i32
= aR uint64 | extui i8 i64
= aS fp16 | uitofp i8 f16
= aT bf16 | uitofp i8 bf16
= aU fp32 | uitofp i8 f32
= aV fp64 | uitofp i8 f64
= aW int32 | extui i16 i32
= aX int64 | extui i16 i64
= aY uint32 | extui i16 i32
= aZ uint64 | extui i16 i64
= a0 fp16 | uitofp i16 f16
= a1 bf16 | uitofp i16 bf16
= a2 fp32 | uitofp i16 f32
= a3 fp64 | uitofp i16 f64
= a4 int64 | extui i32 i64
= a5 uint64 | extui i32 i64
= a6 fp16 | uitofp i32 f16
= a7 bf16 | uitofp i32 bf16
= a8 fp32 | uitofp i32 f32
= a9 fp64 | uitofp i32 f64
= ba fp16 | uitofp i64 f16
= bb bf16 | uitofp i64 bf16
= bc fp32 | uitofp i64 f32
= bd fp64 | uitofp i64 f64
= be fp16 | fp_to_fp f8E4M3FN f16
= bf bf16 | fp_to_fp f8E4M3FN bf16
= bg fp32 | fp_to_fp f8E4M3FN f32
= bh fp16 | fp_to_fp f8E5M2 f16
= bi bf16 | fp_to_fp f8E5M2 bf16
= bj fp32 | fp_to_fp f8E5M2 f32
= bk int32 | extf f16 f32;fptosi f32 i32
= bl int64 | extf f16 f32;fptosi f32 i64
= bm uint32 | extf f16 f32;fptoui f32 i32
= bn uint64 | extf f16 f32;fptoui f32 i64
= bo fp16
= bp bf16 | extf f16 f32;truncf f32 bf16
= bq fp32 | extf f16 f32
= br fp64 | extf f16 f32;extf f32 f64
= bs int32 | extf bf16 f32;fptosi f32 i32
= bt int64 | extf bf16 f32;fptosi f32 i64
= bu uint32 | extf bf16 f32;fptoui f32 i32
= bv uint64 | extf bf16 f32;fptoui f32 i64
= bw fp16 | extf bf16 f32;truncf f32 f16
= bx bf16
= by fp32 | extf bf16 f32
= bz fp64 | extf bf16 f32;extf f32 f64
= bA int32 | fptosi f32 i32
= bB int64 | fptosi f32 i64
= bC uint32 | fptoui f32 i32
= bD uint64 | fptoui f32 i64
= bE fp16 | truncf f32 f16
= bF bf16 | truncf f32 bf16
= bG fp32
= bH fp64 | extf f32 f64
= bI int32 | fptosi f64 i32
= bJ int64 | fptosi f64 i64
= bK uint32 | fptoui f64 i32
= bL uint64 | fptoui f64 i64
= bM fp16 | truncf f64 f16
= bN bf16 | truncf f64 bf16
= bO fp32 | truncf f64 f32
= bP fp64
= bQ int64 | ptr_to_int *i32 i64
= bR uint64 | ptr_to_int *i32 i64
= bS int64 | ptr_to_int *f32 i64
= bT uint64 | ptr_to_int *f32 i64
> int1 ------aaab----acad----aeafagah
> int8 ------aiaj----akal----amanaoap
> int16 ------aqar----asat----auavawax
> int32 ------ayaz----aAaB----aCaDaEaF
> int64 ------aGaH----aIaJ----aKaLaMaN
> uint8 ------aOaP----aQaR----aSaTaUaV
> uint16 ------aWaX----aYaZ----a0a1a2a3
> uint32 ------aya4----aAa5----a6a7a8a9
> uint64 ------aGaH----aIaJ----babbbcbd
> fp8e4nv ----------------------bebfbg!!
> fp8e5 ----------------------bhbibj!!
> fp16 ------bkbl----bmbn----bobpbqbr
> bf16 ------bsbt----bubv----bwbxbybz
> fp32 ------bAbB----bCbD----bEbFbGbH
> fp64 ------bIbJ----bKbL----bMbNbObP
> *int32 --------bQ------bR------------
> *fp32 --------bS------bT------------
> &fp32 ------------------------------
> bool:1 ------aaab----acad----aeafagah
> bool:0 ------aaab----acad----aeafagah
> int:0 ------ayaz----aAaB----aCaDaEaF
> int:1 ------ayaz----aAaB----aCaDaEaF
> int:-1 ------ayaz----aAaB----aCaDaEaF
> int:100 ------ayaz----aAaB----aCaDaEaF
> int:200 ------ayaz----aAaB----aCaDaEaF
> int:-200 ------ayaz----aAaB----aCaDaEaF
> int:40000 ------ayaz----aAaB----aCaDaEaF
> int:70000 ------ayaz----aAaB----aCaDaEaF
> int:3000000000 ------aya4----aAa5----a6a7a8a9
> int:-3000000000 ------aGaH----aIaJ----aKaLaMaN
> int:1099511627776 ------aGaH----aIaJ----aKaLaMaN
> int:9223372036854775808 ------aGaH----aIaJ----babbbcbd
> int:18446744073709551616 ------------------------------
> float:0000000000000000 ------bAbB----bCbD----bEbFbGbH
> float:3fe0000000000000 ------bAbB----bCbD----bEbFbGbH
> float:bfe0000000000000 ------bAbB----bCbD----bEbFbGbH
> float:37a16c262777579c ------bIbJ----bKbL----bMbNbObP
> float:7e37e43c8800759c ------bIbJ----bKbL----bMbNbObP
> none ------------------------------
# atomic_max
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int32 | extui i1 i32
= ab int64 | extui i1 i64
= ac uint32 | extui i1 i32
= ad uint64 | extui i1 i64
= ae fp32 | uitofp i1 f32
= af fp64 | uitofp i1 f64
= ag int32 | extsi i8 i32
= ah int64 | extsi i8 i64
= ai uint32 | extsi i8 i32
= aj uint64 | extsi i8 i64
= ak fp32 | sitofp i8 f32
= al fp64 | sitofp i8 f64
= am int32 | extsi i16 i32
= an int64 | extsi i16 i64
= ao uint32 | extsi i16 i32
= ap uint64 | extsi i16 i64
= aq fp32 | sitofp i16 f32
= ar fp64 | sitofp i16 f64
= as int32
= at int64 | extsi i32 i64
= au uint32
= av uint64 | extsi i32 i64
= aw fp32 | sitofp i32 f32
= ax fp64 | sitofp i32 f64
= ay int32 | trunci i64 i32
= az int64
= aA uint32 | trunci i64 i32
= aB uint64
= aC fp32 | sitofp i64 f32
= aD fp64 | sitofp i64 f64
= aE int32 | extui i8 i32
= aF int64 | extui i8 i64
= aG uint32 | extui i8 i32
= aH uint64 | extui i8 i64
= aI fp32 | uitofp i8 f32
= aJ fp64 | uitofp i8 f64
= aK int32 | extui i16 i32
= aL int64 | extui i16 i64
= aM uint32 | extui i16 i32
= aN uint64 | extui i16 i64
= aO fp32 | uitofp i16 f32
= aP fp64 | uitofp i16 f64
= aQ int64 | extui i32 i64
= aR uint64 | extui i32 i64
= aS fp32 | uitofp i32 f32
= aT fp64 | uitofp i32 f64
= aU fp32 | uitofp i64 f32
= aV fp64 | uitofp i64 f64
= aW fp32 | fp_to_fp f8E4M3FN f32
= aX fp32 | fp_to_fp f8E5M2 f32
= aY int32 | extf f16 f32;fptosi f32 i32
= aZ int64 | extf f16 f32;fptosi f32 i64
= a0 uint32 | extf f16 f32;fptoui f32 i32
= a1 uint64 | extf f16 f32;fptoui f32 i64
= a2 fp32 | extf f16 f32
= a3 fp64 | extf f16 f32;extf f32 f64
= a4 int32 | extf bf16 f32;fptosi f32 i32
= a5 int64 | extf bf16 f32;fptosi f32 i64
= a6 uint32 | extf bf16 f32;fptoui f32 i32
= a7 uint64 | extf bf16 f32;fptoui f32 i64
= a8 fp32 | extf bf16 f32
= a9 fp64 | extf bf16 f32;extf f32 f64
= ba int32 | fptosi f32 i32
= bb int64 | fptosi f32 i64
= bc uint32 | fptoui f32 i32
= bd uint64 | fptoui f32 i64
= be fp32
= bf fp64 | extf f32 f64
= bg int32 | fptosi f64 i32
= bh int64 | fptosi f64 i64
= bi uint32 | fptoui f64 i32
= bj uint64 | fptoui f64 i64
= bk fp32 | truncf f64 f32
= bl fp64
= bm int64 | ptr_to_int *i32 i64
= bn uint64 | ptr_to_int *i32 i64
= bo int64 | ptr_to_int *f32 i64
= bp uint64 | ptr_to_int *f32 i64
> int1 ------aaab----acad--------aeaf
> int8 ------agah----aiaj--------akal
> int16 ------aman----aoap--------aqar
> int32 ------asat----auav--------awax
> int64 ------ayaz----aAaB--------aCaD
> uint8 ------aEaF----aGaH--------aIaJ
> uint16 ------aKaL----aMaN--------aOaP
> uint32 ------asaQ----auaR--------aSaT
> uint64 ------ayaz----aAaB--------aUaV
> fp8e4nv --------------------------aW!!
> fp8e5 --------------------------aX!!
> fp16 ------aYaZ----a0a1--------a2a3
> bf16 ------a4a5----a6a7--------a8a9
> fp32 ------babb----bcbd--------bebf
> fp64 ------bgbh----bibj--------bkbl
> *int32 --------bm------bn------------
> *fp32 --------bo------bp------------
> &fp32 ------------------------------
> bool:1 ------aaab----acad--------aeaf
> bool:0 ------aaab----acad--------aeaf
> int:0 ------asat----auav--------awax
> int:1 ------asat----auav--------awax
> int:-1 ------asat----auav--------awax
> int:100 ------asat----auav--------awax
> int:200 ------asat----auav--------awax
> int:-200 ------asat----auav--------awax
> int:40000 ------asat----auav--------awax
> int:70000 ------asat----auav--------awax
> int:3000000000 ------asaQ----auaR--------aSaT
> int:-3000000000 ------ayaz----aAaB--------aCaD
> int:1099511627776 ------ayaz----aAaB--------aCaD
> int:9223372036854775808 ------ayaz----aAaB--------aUaV
> int:18446744073709551616 ------------------------------
> float:0000000000000000 ------babb----bcbd--------bebf
> float:3fe0000000000000 ------babb----bcbd--------bebf
> float:bfe0000000000000 ------babb----bcbd--------bebf
> float:37a16c262777579c ------bgbh----bibj--------bkbl
> float:7e37e43c8800759c ------bgbh----bibj--------bkbl
> none ------------------------------
# atomic_min
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int32 | extui i1 i32
= ab int64 | extui i1 i64
= ac uint32 | extui i1 i32
= ad uint64 | extui i1 i64
= ae fp32 | uitofp i1 f32
= af fp64 | uitofp i1 f64
= ag int32 | extsi i8 i32
= ah int64 | extsi i8 i64
= ai uint32 | extsi i8 i32
= aj uint64 | extsi i8 i64
= ak fp32 | sitofp i8 f32
= al fp64 | sitofp i8 f64
= am int32 | extsi i16 i32
= an int64 | extsi i16 i64
= ao uint32 | extsi i16 i32
= ap uint64 | extsi i16 i64
= aq fp32 | sitofp i16 f32
= ar fp64 | sitofp i16 f64
= as int32
= at int64 | extsi i32 i64
= au uint32
= av uint64 | extsi i32 i64
= aw fp32 | sitofp i32 f32
= ax fp64 | sitofp i32 f64
= ay int32 | trunci i64 i32
= az int64
= aA uint32 | trunci i64 i32
= aB uint64
= aC fp32 | sitofp i64 f32
= aD fp64 | sitofp i64 f64
= aE int32 | extui i8 i32
= aF int64 | extui i8 i64
= aG uint32 | extui i8 i32
= aH uint64 | extui i8 i64
= aI fp32 | uitofp i8 f32
= aJ fp64 | uitofp i8 f64
= aK int32 | extui i16 i32
= aL int64 | extui i16 i64
= aM uint32 | extui i16 i32
= aN uint64 | extui i16 i64
= aO fp32 | uitofp i16 f32
= aP fp64 | uitofp i16 f64
= aQ int64 | extui i32 i64
= aR uint64 | extui i32 i64
= aS fp32 | uitofp i32 f32
= aT fp64 | uitofp i32 f64
= aU fp32 | uitofp i64 f32
= aV fp64 | uitofp i64 f64
= aW fp32 | fp_to_fp f8E4M3FN f32
= aX fp32 | fp_to_fp f8E5M2 f32
= aY int32 | extf f16 f32;fptosi f32 i32
= aZ int64 | extf f16 f32;fptosi f32 i64
= a0 uint32 | extf f16 f32;fptoui f32 i32
= a1 uint64 | extf f16 f32;fptoui f32 i64
= a2 fp32 | extf f16 f32
= a3 fp64 | extf f16 f32;extf f32 f64
= a4 int32 | extf bf16 f32;fptosi f32 i32
= a5 int64 | extf bf16 f32;fptosi f32 i64
= a6 uint32 | extf bf16 f32;fptoui f32 i32
= a7 uint64 | extf bf16 f32;fptoui f32 i64
= a8 fp32 | extf bf16 f32
= a9 fp64 | extf bf16 f32;extf f32 f64
= ba int32 | fptosi f32 i32
= bb int64 | fptosi f32 i64
= bc uint32 | fptoui f32 i32
= bd uint64 | fptoui f32 i64
= be fp32
= bf fp64 | extf f32 f64
= bg int32 | fptosi f64 i32
= bh int64 | fptosi f64 i64
= bi uint32 | fptoui f64 i32
= bj uint64 | fptoui f64 i64
= bk fp32 | truncf f64 f32
= bl fp64
= bm int64 | ptr_to_int *i32 i64
= bn uint64 | ptr_to_int *i32 i64
= bo int64 | ptr_to_int *f32 i64
= bp uint64 | ptr_to_int *f32 i64
> int1 ------aaab----acad--------aeaf
> int8 ------agah----aiaj--------akal
> int16 ------aman----aoap--------aqar
> int32 ------asat----auav--------awax
> int64 ------ayaz----aAaB--------aCaD
> uint8 ------aEaF----aGaH--------aIaJ
> uint16 ------aKaL----aMaN--------aOaP
> uint32 ------asaQ----auaR--------aSaT
> uint64 ------ayaz----aAaB--------aUaV
> fp8e4nv --------------------------aW!!
> fp8e5 --------------------------aX!!
> fp16 ------aYaZ----a0a1--------a2a3
> bf16 ------a4a5----a6a7--------a8a9
> fp32 ------babb----bcbd--------bebf
> fp64 ------bgbh----bibj--------bkbl
> *int32 --------bm------bn------------
> *fp32 --------bo------bp------------
> &fp32 ------------------------------
> bool:1 ------aaab----acad--------aeaf
> bool:0 ------aaab----acad--------aeaf
> int:0 ------asat----auav--------awax
> int:1 ------asat----auav--------awax
> int:-1 ------asat----auav--------awax
> int:100 ------asat----auav--------awax
> int:200 ------asat----auav--------awax
> int:-200 ------asat----auav--------awax
> int:40000 ------asat----auav--------awax
> int:70000 ------asat----auav--------awax
> int:3000000000 ------asaQ----auaR--------aSaT
> int:-3000000000 ------ayaz----aAaB--------aCaD
> int:1099511627776 ------ayaz----aAaB--------aCaD
> int:9223372036854775808 ------ayaz----aAaB--------aUaV
> int:18446744073709551616 ------------------------------
> float:0000000000000000 ------babb----bcbd--------bebf
> float:3fe0000000000000 ------babb----bcbd--------bebf
> float:bfe0000000000000 ------babb----bcbd--------bebf
> float:37a16c262777579c ------bgbh----bibj--------bkbl
> float:7e37e43c8800759c ------bgbh----bibj--------bkbl
> none ------------------------------
# atomic_and
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int32 | extui i1 i32
= ab int64 | extui i1 i64
= ac uint32 | extui i1 i32
= ad uint64 | extui i1 i64
= ae fp32 | uitofp i1 f32
= af fp64 | uitofp i1 f64
= ag int32 | extsi i8 i32
= ah int64 | extsi i8 i64
= ai uint32 | extsi i8 i32
= aj uint64 | extsi i8 i64
= ak fp32 | sitofp i8 f32
= al fp64 | sitofp i8 f64
= am int32 | extsi i16 i32
= an int64 | extsi i16 i64
= ao uint32 | extsi i16 i32
= ap uint64 | extsi i16 i64
= aq fp32 | sitofp i16 f32
= ar fp64 | sitofp i16 f64
= as int32
= at int64 | extsi i32 i64
= au uint32
= av uint64 | extsi i32 i64
= aw fp32 | sitofp i32 f32
= ax fp64 | sitofp i32 f64
= ay int32 | trunci i64 i32
= az int64
= aA uint32 | trunci i64 i32
= aB uint64
= aC fp32 | sitofp i64 f32
= aD fp64 | sitofp i64 f64
= aE int32 | extui i8 i32
= aF int64 | extui i8 i64
= aG uint32 | extui i8 i32
= aH uint64 | extui i8 i64
= aI fp32 | uitofp i8 f32
= aJ fp64 | uitofp i8 f64
= aK int32 | extui i16 i32
= aL int64 | extui i16 i64
= aM uint32 | extui i16 i32
= aN uint64 | extui i16 i64
= aO fp32 | uitofp i16 f32
= aP fp64 | uitofp i16 f64
= aQ int64 | extui i32 i64
= aR uint64 | extui i32 i64
= aS fp32 | uitofp i32 f32
= aT fp64 | uitofp i32 f64
= aU fp32 | uitofp i64 f32
= aV fp64 | uitofp i64 f64
= aW fp32 | fp_to_fp f8E4M3FN f32
= aX fp32 | fp_to_fp f8E5M2 f32
= aY int32 | extf f16 f32;fptosi f32 i32
= aZ int64 | extf f16 f32;fptosi f32 i64
= a0 uint32 | extf f16 f32;fptoui f32 i32
= a1 uint64 | extf f16 f32;fptoui f32 i64
= a2 fp32 | extf f16 f32
= a3 fp64 | extf f16 f32;extf f32 f64
= a4 int32 | extf bf16 f32;fptosi f32 i32
= a5 int64 | extf bf16 f32;fptosi f32 i64
= a6 uint32 | extf bf16 f32;fptoui f32 i32
= a7 uint64 | extf bf16 f32;fptoui f32 i64
= a8 fp32 | extf bf16 f32
= a9 fp64 | extf bf16 f32;extf f32 f64
= ba int32 | fptosi f32 i32
= bb int64 | fptosi f32 i64
= bc uint32 | fptoui f32 i32
= bd uint64 | fptoui f32 i64
= be fp32
= bf fp64 | extf f32 f64
= bg int32 | fptosi f64 i32
= bh int64 | fptosi f64 i64
= bi uint32 | fptoui f64 i32
= bj uint64 | fptoui f64 i64
= bk fp32 | truncf f64 f32
= bl fp64
= bm int64 | ptr_to_int *i32 i64
= bn uint64 | ptr_to_int *i32 i64
= bo int64 | ptr_to_int *f32 i64
= bp uint64 | ptr_to_int *f32 i64
> int1 ------aaab----acad--------aeaf
> int8 ------agah----aiaj--------akal
> int16 ------aman----aoap--------aqar
> int32 ------asat----auav--------awax
> int64 ------ayaz----aAaB--------aCaD
> uint8 ------aEaF----aGaH--------aIaJ
> uint16 ------aKaL----aMaN--------aOaP
> uint32 ------asaQ----auaR--------aSaT
> uint64 ------ayaz----aAaB--------aUaV
> fp8e4nv --------------------------aW!!
> fp8e5 --------------------------aX!!
> fp16 ------aYaZ----a0a1--------a2a3
> bf16 ------a4a5----a6a7--------a8a9
> fp32 ------babb----bcbd--------bebf
> fp64 ------bgbh----bibj--------bkbl
> *int32 --------bm------bn------------
> *fp32 --------bo------bp------------
> &fp32 ------------------------------
> bool:1 ------aaab----acad--------aeaf
> bool:0 ------aaab----acad--------aeaf
> int:0 ------asat----auav--------awax
> int:1 ------asat----auav--------awax
> int:-1 ------asat----auav--------awax
> int:100 ------asat----auav--------awax
> int:200 ------asat----auav--------awax
> int:-200 ------asat----auav--------awax
> int:40000 ------asat----auav--------awax
> int:70000 ------asat----auav--------awax
> int:3000000000 ------asaQ----auaR--------aSaT
> int:-3000000000 ------ayaz----aAaB--------aCaD
> int:1099511627776 ------ayaz----aAaB--------aCaD
> int:9223372036854775808 ------ayaz----aAaB--------aUaV
> int:18446744073709551616 ------------------------------
> float:0000000000000000 ------babb----bcbd--------bebf
> float:3fe0000000000000 ------babb----bcbd--------bebf
> float:bfe0000000000000 ------babb----bcbd--------bebf
> float:37a16c262777579c ------bgbh----bibj--------bkbl
> float:7e37e43c8800759c ------bgbh----bibj--------bkbl
> none ------------------------------
# atomic_or
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int32 | extui i1 i32
= ab int64 | extui i1 i64
= ac uint32 | extui i1 i32
= ad uint64 | extui i1 i64
= ae fp32 | uitofp i1 f32
= af fp64 | uitofp i1 f64
= ag int32 | extsi i8 i32
= ah int64 | extsi i8 i64
= ai uint32 | extsi i8 i32
= aj uint64 | extsi i8 i64
= ak fp32 | sitofp i8 f32
= al fp64 | sitofp i8 f64
= am int32 | extsi i16 i32
= an int64 | extsi i16 i64
= ao uint32 | extsi i16 i32
= ap uint64 | extsi i16 i64
= aq fp32 | sitofp i16 f32
= ar fp64 | sitofp i16 f64
= as int32
= at int64 | extsi i32 i64
= au uint32
= av uint64 | extsi i32 i64
= aw fp32 | sitofp i32 f32
= ax fp64 | sitofp i32 f64
= ay int32 | trunci i64 i32
= az int64
= aA uint32 | trunci i64 i32
= aB uint64
= aC fp32 | sitofp i64 f32
= aD fp64 | sitofp i64 f64
= aE int32 | extui i8 i32
= aF int64 | extui i8 i64
= aG uint32 | extui i8 i32
= aH uint64 | extui i8 i64
= aI fp32 | uitofp i8 f32
= aJ fp64 | uitofp i8 f64
= aK int32 | extui i16 i32
= aL int64 | extui i16 i64
= aM uint32 | extui i16 i32
= aN uint64 | extui i16 i64
= aO fp32 | uitofp i16 f32
= aP fp64 | uitofp i16 f64
= aQ int64 | extui i32 i64
= aR uint64 | extui i32 i64
= aS fp32 | uitofp i32 f32
= aT fp64 | uitofp i32 f64
= aU fp32 | uitofp i64 f32
= aV fp64 | uitofp i64 f64
= aW fp32 | fp_to_fp f8E4M3FN f32
= aX fp32 | fp_to_fp f8E5M2 f32
= aY int32 | extf f16 f32;fptosi f32 i32
= aZ int64 | extf f16 f32;fptosi f32 i64
= a0 uint32 | extf f16 f32;fptoui f32 i32
= a1 uint64 | extf f16 f32;fptoui f32 i64
= a2 fp32 | extf f16 f32
= a3 fp64 | extf f16 f32;extf f32 f64
= a4 int32 | extf bf16 f32;fptosi f32 i32
= a5 int64 | extf bf16 f32;fptosi f32 i64
= a6 uint32 | extf bf16 f32;fptoui f32 i32
= a7 uint64 | extf bf16 f32;fptoui f32 i64
= a8 fp32 | extf bf16 f32
= a9 fp64 | extf bf16 f32;extf f32 f64
= ba int32 | fptosi f32 i32
= bb int64 | fptosi f32 i64
= bc uint32 | fptoui f32 i32
= bd uint64 | fptoui f32 i64
= be fp32
= bf fp64 | extf f32 f64
= bg int32 | fptosi f64 i32
= bh int64 | fptosi f64 i64
= bi uint32 | fptoui f64 i32
= bj uint64 | fptoui f64 i64
= bk fp32 | truncf f64 f32
= bl fp64
= bm int64 | ptr_to_int *i32 i64
= bn uint64 | ptr_to_int *i32 i64
= bo int64 | ptr_to_int *f32 i64
= bp uint64 | ptr_to_int *f32 i64
> int1 ------aaab----acad--------aeaf
> int8 ------agah----aiaj--------akal
> int16 ------aman----aoap--------aqar
> int32 ------asat----auav--------awax
> int64 ------ayaz----aAaB--------aCaD
> uint8 ------aEaF----aGaH--------aIaJ
> uint16 ------aKaL----aMaN--------aOaP
> uint32 ------asaQ----auaR--------aSaT
> uint64 ------ayaz----aAaB--------aUaV
> fp8e4nv --------------------------aW!!
> fp8e5 --------------------------aX!!
> fp16 ------aYaZ----a0a1--------a2a3
> bf16 ------a4a5----a6a7--------a8a9
> fp32 ------babb----bcbd--------bebf
> fp64 ------bgbh----bibj--------bkbl
> *int32 --------bm------bn------------
> *fp32 --------bo------bp------------
> &fp32 ------------------------------
> bool:1 ------aaab----acad--------aeaf
> bool:0 ------aaab----acad--------aeaf
> int:0 ------asat----auav--------awax
> int:1 ------asat----auav--------awax
> int:-1 ------asat----auav--------awax
> int:100 ------asat----auav--------awax
> int:200 ------asat----auav--------awax
> int:-200 ------asat----auav--------awax
> int:40000 ------asat----auav--------awax
> int:70000 ------asat----auav--------awax
> int:3000000000 ------asaQ----auaR--------aSaT
> int:-3000000000 ------ayaz----aAaB--------aCaD
> int:1099511627776 ------ayaz----aAaB--------aCaD
> int:9223372036854775808 ------ayaz----aAaB--------aUaV
> int:18446744073709551616 ------------------------------
> float:0000000000000000 ------babb----bcbd--------bebf
> float:3fe0000000000000 ------babb----bcbd--------bebf
> float:bfe0000000000000 ------babb----bcbd--------bebf
> float:37a16c262777579c ------bgbh----bibj--------bkbl
> float:7e37e43c8800759c ------bgbh----bibj--------bkbl
> none ------------------------------
# atomic_xor
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int32 | extui i1 i32
= ab int64 | extui i1 i64
= ac uint32 | extui i1 i32
= ad uint64 | extui i1 i64
= ae fp32 | uitofp i1 f32
= af fp64 | uitofp i1 f64
= ag int32 | extsi i8 i32
= ah int64 | extsi i8 i64
= ai uint32 | extsi i8 i32
= aj uint64 | extsi i8 i64
= ak fp32 | sitofp i8 f32
= al fp64 | sitofp i8 f64
= am int32 | extsi i16 i32
= an int64 | extsi i16 i64
= ao uint32 | extsi i16 i32
= ap uint64 | extsi i16 i64
= aq fp32 | sitofp i16 f32
= ar fp64 | sitofp i16 f64
= as int32
= at int64 | extsi i32 i64
= au uint32
= av uint64 | extsi i32 i64
= aw fp32 | sitofp i32 f32
= ax fp64 | sitofp i32 f64
= ay int32 | trunci i64 i32
= az int64
= aA uint32 | trunci i64 i32
= aB uint64
= aC fp32 | sitofp i64 f32
= aD fp64 | sitofp i64 f64
= aE int32 | extui i8 i32
= aF int64 | extui i8 i64
= aG uint32 | extui i8 i32
= aH uint64 | extui i8 i64
= aI fp32 | uitofp i8 f32
= aJ fp64 | uitofp i8 f64
= aK int32 | extui i16 i32
= aL int64 | extui i16 i64
= aM uint32 | extui i16 i32
= aN uint64 | extui i16 i64
= aO fp32 | uitofp i16 f32
= aP fp64 | uitofp i16 f64
= aQ int64 | extui i32 i64
= aR uint64 | extui i32 i64
= aS fp32 | uitofp i32 f32
= aT fp64 | uitofp i32 f64
= aU fp32 | uitofp i64 f32
= aV fp64 | uitofp i64 f64
= aW fp32 | fp_to_fp f8E4M3FN f32
= aX fp32 | fp_to_fp f8E5M2 f32
= aY int32 | extf f16 f32;fptosi f32 i32
= aZ int64 | extf f16 f32;fptosi f32 i64
= a0 uint32 | extf f16 f32;fptoui f32 i32
= a1 uint64 | extf f16 f32;fptoui f32 i64
= a2 fp32 | extf f16 f32
= a3 fp64 | extf f16 f32;extf f32 f64
= a4 int32 | extf bf16 f32;fptosi f32 i32
= a5 int64 | extf bf16 f32;fptosi f32 i64
= a6 uint32 | extf bf16 f32;fptoui f32 i32
= a7 uint64 | extf bf16 f32;fptoui f32 i64
= a8 fp32 | extf bf16 f32
= a9 fp64 | extf bf16 f32;extf f32 f64
= ba int32 | fptosi f32 i32
= bb int64 | fptosi f32 i64
= bc uint32 | fptoui f32 i32
= bd uint64 | fptoui f32 i64
= be fp32
= bf fp64 | extf f32 f64
= bg int32 | fptosi f64 i32
= bh int64 | fptosi f64 i64
= bi uint32 | fptoui f64 i32
= bj uint64 | fptoui f64 i64
= bk fp32 | truncf f64 f32
= bl fp64
= bm int64 | ptr_to_int *i32 i64
= bn uint64 | ptr_to_int *i32 i64
= bo int64 | ptr_to_int *f32 i64
= bp uint64 | ptr_to_int *f32 i64
> int1 ------aaab----acad--------aeaf
> int8 ------agah----aiaj--------akal
> int16 ------aman----aoap--------aqar
> int32 ------asat----auav--------awax
> int64 ------ayaz----aAaB--------aCaD
> uint8 ------aEaF----aGaH--------aIaJ
> uint16 ------aKaL----aMaN--------aOaP
> uint32 ------asaQ----auaR--------aSaT
> uint64 ------ayaz----aAaB--------aUaV
> fp8e4nv --------------------------aW!!
> fp8e5 --------------------------aX!!
> fp16 ------aYaZ----a0a1--------a2a3
> bf16 ------a4a5----a6a7--------a8a9
> fp32 ------babb----bcbd--------bebf
> fp64 ------bgbh----bibj--------bkbl
> *int32 --------bm------bn------------
> *fp32 --------bo------bp------------
> &fp32 ------------------------------
> bool:1 ------aaab----acad--------aeaf
> bool:0 ------aaab----acad--------aeaf
> int:0 ------asat----auav--------awax
> int:1 ------asat----auav--------awax
> int:-1 ------asat----auav--------awax
> int:100 ------asat----auav--------awax
> int:200 ------asat----auav--------awax
> int:-200 ------asat----auav--------awax
> int:40000 ------asat----auav--------awax
> int:70000 ------asat----auav--------awax
> int:3000000000 ------asaQ----auaR--------aSaT
> int:-3000000000 ------ayaz----aAaB--------aCaD
> int:1099511627776 ------ayaz----aAaB--------aCaD
> int:9223372036854775808 ------ayaz----aAaB--------aUaV
> int:18446744073709551616 ------------------------------
> float:0000000000000000 ------babb----bcbd--------bebf
> float:3fe0000000000000 ------babb----bcbd--------bebf
> float:bfe0000000000000 ------babb----bcbd--------bebf
> float:37a16c262777579c ------bgbh----bibj--------bkbl
> float:7e37e43c8800759c ------bgbh----bibj--------bkbl
> none ------------------------------
# atomic_xchg
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa int32 | extui i1 i32
= ab int64 | extui i1 i64
= ac uint32 | extui i1 i32
= ad uint64 | extui i1 i64
= ae fp32 | uitofp i1 f32
= af fp64 | uitofp i1 f64
= ag int32 | extsi i8 i32
= ah int64 | extsi i8 i64
= ai uint32 | extsi i8 i32
= aj uint64 | extsi i8 i64
= ak fp32 | sitofp i8 f32
= al fp64 | sitofp i8 f64
= am int32 | extsi i16 i32
= an int64 | extsi i16 i64
= ao uint32 | extsi i16 i32
= ap uint64 | extsi i16 i64
= aq fp32 | sitofp i16 f32
= ar fp64 | sitofp i16 f64
= as int32
= at int64 | extsi i32 i64
= au uint32
= av uint64 | extsi i32 i64
= aw fp32 | sitofp i32 f32
= ax fp64 | sitofp i32 f64
= ay int32 | trunci i64 i32
= az int64
= aA uint32 | trunci i64 i32
= aB uint64
= aC fp32 | sitofp i64 f32
= aD fp64 | sitofp i64 f64
= aE int32 | extui i8 i32
= aF int64 | extui i8 i64
= aG uint32 | extui i8 i32
= aH uint64 | extui i8 i64
= aI fp32 | uitofp i8 f32
= aJ fp64 | uitofp i8 f64
= aK int32 | extui i16 i32
= aL int64 | extui i16 i64
= aM uint32 | extui i16 i32
= aN uint64 | extui i16 i64
= aO fp32 | uitofp i16 f32
= aP fp64 | uitofp i16 f64
= aQ int64 | extui i32 i64
= aR uint64 | extui i32 i64
= aS fp32 | uitofp i32 f32
= aT fp64 | uitofp i32 f64
= aU fp32 | uitofp i64 f32
= aV fp64 | uitofp i64 f64
= aW fp32 | fp_to_fp f8E4M3FN f32
= aX fp32 | fp_to_fp f8E5M2 f32
= aY int32 | extf f16 f32;fptosi f32 i32
= aZ int64 | extf f16 f32;fptosi f32 i64
= a0 uint32 | extf f16 f32;fptoui f32 i32
= a1 uint64 | extf f16 f32;fptoui f32 i64
= a2 fp32 | extf f16 f32
= a3 fp64 | extf f16 f32;extf f32 f64
= a4 int32 | extf bf16 f32;fptosi f32 i32
= a5 int64 | extf bf16 f32;fptosi f32 i64
= a6 uint32 | extf bf16 f32;fptoui f32 i32
= a7 uint64 | extf bf16 f32;fptoui f32 i64
= a8 fp32 | extf bf16 f32
= a9 fp64 | extf bf16 f32;extf f32 f64
= ba int32 | fptosi f32 i32
= bb int64 | fptosi f32 i64
= bc uint32 | fptoui f32 i32
= bd uint64 | fptoui f32 i64
= be fp32
= bf fp64 | extf f32 f64
= bg int32 | fptosi f64 i32
= bh int64 | fptosi f64 i64
= bi uint32 | fptoui f64 i32
= bj uint64 | fptoui f64 i64
= bk fp32 | truncf f64 f32
= bl fp64
= bm int64 | ptr_to_int *i32 i64
= bn uint64 | ptr_to_int *i32 i64
= bo int64 | ptr_to_int *f32 i64
= bp uint64 | ptr_to_int *f32 i64
> int1 ------aaab----acad--------aeaf
> int8 ------agah----aiaj--------akal
> int16 ------aman----aoap--------aqar
> int32 ------asat----auav--------awax
> int64 ------ayaz----aAaB--------aCaD
> uint8 ------aEaF----aGaH--------aIaJ
> uint16 ------aKaL----aMaN--------aOaP
> uint32 ------asaQ----auaR--------aSaT
> uint64 ------ayaz----aAaB--------aUaV
> fp8e4nv --------------------------aW!!
> fp8e5 --------------------------aX!!
> fp16 ------aYaZ----a0a1--------a2a3
> bf16 ------a4a5----a6a7--------a8a9
> fp32 ------babb----bcbd--------bebf
> fp64 ------bgbh----bibj--------bkbl
> *int32 --------bm------bn------------
> *fp32 --------bo------bp------------
> &fp32 ------------------------------
> bool:1 ------aaab----acad--------aeaf
> bool:0 ------aaab----acad--------aeaf
> int:0 ------asat----auav--------awax
> int:1 ------asat----auav--------awax
> int:-1 ------asat----auav--------awax
> int:100 ------asat----auav--------awax
> int:200 ------asat----auav--------awax
> int:-200 ------asat----auav--------awax
> int:40000 ------asat----auav--------awax
> int:70000 ------asat----auav--------awax
> int:3000000000 ------asaQ----auaR--------aSaT
> int:-3000000000 ------ayaz----aAaB--------aCaD
> int:1099511627776 ------ayaz----aAaB--------aCaD
> int:9223372036854775808 ------ayaz----aAaB--------aUaV
> int:18446744073709551616 ------------------------------
> float:0000000000000000 ------babb----bcbd--------bebf
> float:3fe0000000000000 ------babb----bcbd--------bebf
> float:bfe0000000000000 ------babb----bcbd--------bebf
> float:37a16c262777579c ------bgbh----bibj--------bkbl
> float:7e37e43c8800759c ------bgbh----bibj--------bkbl
> none ------------------------------
# atomic_cas
| int1,same int1,int32 int1,uint32 int1,fp32 int1,int:1 int1,float:3fe0000000000000 int8,same int8,int32 int8,uint32 int8,fp32 int8,int:1 int8,float:3fe0000000000000 int16,same int16,int32 int16,uint32 int16,fp32 int16,int:1 int16,float:3fe0000000000000 int32,same int32,int32 int32,uint32 int32,fp32 int32,int:1 int32,float:3fe0000000000000 int64,same int64,int32 int64,uint32 int64,fp32 int64,int:1 int64,float:3fe0000000000000 uint8,same uint8,int32 uint8,uint32 uint8,fp32 uint8,int:1 uint8,float:3fe0000000000000 uint16,same uint16,int32 uint16,uint32 uint16,fp32 uint16,int:1 uint16,float:3fe0000000000000 uint32,same uint32,int32 uint32,uint32 uint32,fp32 uint32,int:1 uint32,float:3fe0000000000000 uint64,same uint64,int32 uint64,uint32 uint64,fp32 uint64,int:1 uint64,float:3fe0000000000000 fp8e4nv,same fp8e4nv,int32 fp8e4nv,uint32 fp8e4nv,fp32 fp8e4nv,int:1 fp8e4nv,float:3fe0000000000000 fp8e5,same fp8e5,int32 fp8e5,uint32 fp8e5,fp32 fp8e5,int:1 fp8e5,float:3fe0000000000000 fp16,same fp16,int32 fp16,uint32 fp16,fp32 fp16,int:1 fp16,float:3fe0000000000000 bf16,same bf16,int32 bf16,uint32 bf16,fp32 bf16,int:1 bf16,float:3fe0000000000000 fp32,same fp32,int32 fp32,uint32 fp32,fp32 fp32,int:1 fp32,float:3fe0000000000000 fp64,same fp64,int32 fp64,uint32 fp64,fp32 fp64,int:1 fp64,float:3fe0000000000000 int:1,same int:1,int32 int:1,uint32 int:1,fp32 int:1,int:1 int:1,float:3fe0000000000000 int:-1,same int:-1,int32 int:-1,uint32 int:-1,fp32 int:-1,int:1 int:-1,float:3fe0000000000000 int:200,same int:200,int32 int:200,uint32 int:200,fp32 int:200,int:1 int:200,float:3fe0000000000000 int:3000000000,same int:3000000000,int32 int:3000000000,uint32 int:3000000000,fp32 int:3000000000,int:1 int:3000000000,float:3fe0000000000000 int:1099511627776,same int:1099511627776,int32 int:1099511627776,uint32 int:1099511627776,fp32 int:1099511627776,int:1 int:1099511627776,float:3fe0000000000000 bool:1,same bool:1,int32 bool:1,uint32 bool:1,fp32 bool:1,int:1 bool:1,float:3fe0000000000000 float:3fe0000000000000,same float:3fe0000000000000,int32 float:3fe0000000000000,uint32 float:3fe0000000000000,fp32 float:3fe0000000000000,int:1 float:3fe0000000000000,float:3fe0000000000000
= a int16 | atomic_cas *i16
= b uint16 | atomic_cas *i16
= c int32 | atomic_cas *i32
= d uint32 | atomic_cas *i32
= e int64 | atomic_cas *i64
= f uint64 | atomic_cas *i64
= g fp16 | atomic_cas *f16
= h bf16 | atomic_cas *bf16
= i fp32 | atomic_cas *f32
= j fp64 | atomic_cas *f64
> int1 ------------------------------------------------------------------------------------------------------------------------------------
> int8 ------------------------------------------------------------------------------------------------------------------------------------
> int16 ------------a-----------------------b-----------------------------------------------------------------------------------------------
> int32 ------------------ccd-c-------------------dcd-c-------------------------------------------ccd-c-ccd-c-ccd-c-dcd-c-------------------
> int64 ------------------------e-----------------------f-----------------------------------------------------------------e-----------------
> uint8 ------------------------------------------------------------------------------------------------------------------------------------
> uint16 ------------a-----------------------b-----------------------------------------------------------------------------------------------
> uint32 ------------------ccd-c-------------------dcd-c-------------------------------------------ccd-c-ccd-c-ccd-c-dcd-c-------------------
> uint64 ------------------------e-----------------------f-----------------------------------------------------------------e-----------------
> fp8e4nv ------------------------------------------------------------------------------------------------------------------------------------
> fp8e5 ------------------------------------------------------------------------------------------------------------------------------------
> fp16 ------------------------------------------------------------------g-----------------------------------------------------------------
> bf16 ------------------------------------------------------------------------h-----------------------------------------------------------
> fp32 ------------------------------------------------------------------------------i--i-i------------------------------------------i--i-i
> fp64 ------------------------------------------------------------------------------------j-----------------------------------------------
# block_index
| offset shape stride advance
= a &fp32 | extui i1 i64
= b &fp32 | extsi i8 i64
= c &fp32 | extsi i16 i64
= d &fp32
= e &fp32 | extsi i32 i64
= f &fp32 | extui i8 i64
= g &fp32 | extui i16 i64
= h &fp32 | extui i32 i64
> int1 -aa-
> int8 -bb-
> int16 -cc-
> int32 deed
> int64 -dd-
> uint8 -ff-
> uint16 -gg-
> uint32 dhhd
> uint64 -dd-
> fp8e4nv ----
> fp8e5 ----
> fp16 ----
> bf16 ----
> fp32 ----
> fp64 ----
> *int32 ----
> *fp32 ----
> &fp32 ----
> bool:1 ----
> bool:0 ----
> int:0 dddd
> int:1 dddd
> int:-1 dddd
> int:100 dddd
> int:200 dddd
> int:-200 dddd
> int:40000 dddd
> int:70000 dddd
> int:3000000000 -dd-
> int:-3000000000 -dd-
> int:1099511627776 -dd-
> int:9223372036854775808 ----
> int:18446744073709551616 ----
> float:0000000000000000 ----
> float:3fe0000000000000 ----
> float:bfe0000000000000 ----
> float:37a16c262777579c ----
> float:7e37e43c8800759c ----
> none ----
> float:8000000000000000 ----
> int:2147483647 dddd
> int:2147483648 -dd-
> int:4294967295 -dd-
> int:4294967296 -dd-
> int:9223372036854775807 -dd-
> int:18446744073709551615 ----
> int:-2147483648 dddd
> int:-2147483649 -dd-
> int:-9223372036854775808 -dd-
> int:-9223372036854775809 ----
> float:3810000000000000 ----
> float:380fffffffffffff ----
> float:47efffffe0000000 ----
> float:47efffffe0000001 ----
> float:7ff0000000000000 ----
> float:fff0000000000000 ----
> float:7ff8000000000000 ----
> float:4000000000000000 ----
> float:0000000000000001 ----
# block_base
| value
= a &int8
= b &int16
= c &int32
= d &int64
= e &uint8
= f &uint16
= g &uint32
= h &uint64
= i &fp8e4nv
= j &fp8e5
= k &fp16
= l &bf16
= m &fp32
= n &fp64
> *int1 a
> *int8 a
> *int16 b
> *int32 c
> *int64 d
> *uint8 e
> *uint16 f
> *uint32 g
> *uint64 h
> *fp8e4nv i
> *fp8e5 j
> *fp16 k
> *bf16 l
> *fp32 m
> *fp64 n
> &fp32 -
> int32 -
# descriptor_index
| shape stride offset
= a fp32 | extui i1 i32
= b fp32 | extui i1 i64
= c fp32 | extsi i8 i32
= d fp32 | extsi i8 i64
= e fp32 | extsi i16 i32
= f fp32 | extsi i16 i64
= g fp32
= h fp32 | extsi i32 i64
= i fp32 | trunci i64 i32
= j fp32 | extui i8 i32
= k fp32 | extui i8 i64
= l fp32 | extui i16 i32
= m fp32 | extui i16 i64
= n fp32 | extui i32 i64
= o fp32 | extf f16 f32;fptosi f32 i32
= p fp32 | extf f16 f32;fptosi f32 i64
= q fp32 | extf bf16 f32;fptosi f32 i32
= r fp32 | extf bf16 f32;fptosi f32 i64
= s fp32 | fptosi f32 i32
= t fp32 | fptosi f32 i64
= u fp32 | fptosi f64 i32
= v fp32 | fptosi f64 i64
= w fp32 | ptr_to_int *i32 i64
= x fp32 | ptr_to_int *f32 i64
> int1 ab-
> int8 cd-
> int16 ef-
> int32 ghg
> int64 ig-
> uint8 jk-
> uint16 lm-
> uint32 gng
> uint64 ig-
> fp8e4nv ---
> fp8e5 ---
> fp16 op-
> bf16 qr-
> fp32 st-
> fp64 uv-
> *int32 -w-
> *fp32 -x-
> &fp32 ---
> bool:1 gg-
> bool:0 gg-
> int:0 ggg
> int:1 ggg
> int:-1 ggg
> int:100 ggg
> int:200 ggg
> int:-200 ggg
> int:40000 ggg
> int:70000 ggg
> int:3000000000 gg-
> int:-3000000000 gg-
> int:1099511627776 gg-
> int:9223372036854775808 ---
> int:18446744073709551616 ---
> float:0000000000000000 gg-
> float:3fe0000000000000 ---
> float:bfe0000000000000 ---
> float:37a16c262777579c ---
> float:7e37e43c8800759c ---
> none ---
> float:8000000000000000 gg-
> int:2147483647 ggg
> int:2147483648 gg-
> int:4294967295 gg-
> int:4294967296 gg-
> int:9223372036854775807 gg-
> int:18446744073709551615 ---
> int:-2147483648 ggg
> int:-2147483649 gg-
> int:-9223372036854775808 gg-
> int:-9223372036854775809 ---
> float:3810000000000000 ---
> float:380fffffffffffff ---
> float:47efffffe0000000 ---
> float:47efffffe0000001 ---
> float:7ff0000000000000 ---
> float:fff0000000000000 ---
> float:7ff8000000000000 ---
> float:4000000000000000 ---
> float:0000000000000001 ---
# descriptor_load
| value
= a int8
= b int16
= c int32
= d int64
= e uint8
= f uint16
= g uint32
= h uint64
= i fp8e4nv
= j fp8e5
= k fp16
= l bf16
= m fp32
= n fp64
> int1 -
> int8 a
> int16 b
> int32 c
> int64 d
> uint8 e
> uint16 f
> uint32 g
> uint64 h
> fp8e4nv i
> fp8e5 j
> fp16 k
> bf16 l
> fp32 m
> fp64 n
# descriptor_store
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= aa void | extui i1 i8
= ab void | extui i1 i16
= ac void | extui i1 i32
= ad void | extui i1 i64
= ae void | uitofp i1 f16
= af void | uitofp i1 bf16
= ag void | uitofp i1 f32
= ah void | uitofp i1 f64
= ai void
= aj void | extsi i8 i16
= ak void | extsi i8 i32
= al void | extsi i8 i64
= am void | sitofp i8 f16
= an void | sitofp i8 bf16
= ao void | sitofp i8 f32
= ap void | sitofp i8 f64
= aq void | trunci i16 i8
= ar void | extsi i16 i32
= as void | extsi i16 i64
= at void | sitofp i16 f16
= au void | sitofp i16 bf16
= av void | sitofp i16 f32
= aw void | sitofp i16 f64
= ax void | trunci i32 i8
= ay void | trunci i32 i16
= az void | extsi i32 i64
= aA void | sitofp i32 f16
= aB void | sitofp i32 bf16
= aC void | sitofp i32 f32
= aD void | sitofp i32 f64
= aE void | trunci i64 i8
= aF void | trunci i64 i16
= aG void | trunci i64 i32
= aH void | sitofp i64 f16
= aI void | sitofp i64 bf16
= aJ void | sitofp i64 f32
= aK void | sitofp i64 f64
= aL void | extui i8 i16
= aM void | extui i8 i32
= aN void | extui i8 i64
= aO void | uitofp i8 f16
= aP void | uitofp i8 bf16
= aQ void | uitofp i8 f32
= aR void | uitofp i8 f64
= aS void | extui i16 i32
= aT void | extui i16 i64
= aU void | uitofp i16 f16
= aV void | uitofp i16 bf16
= aW void | uitofp i16 f32
= aX void | uitofp i16 f64
= aY void | extui i32 i64
= aZ void | uitofp i32 f16
= a0 void | uitofp i32 bf16
= a1 void | uitofp i32 f32
= a2 void | uitofp i32 f64
= a3 void | uitofp i64 f16
= a4 void | uitofp i64 bf16
= a5 void | uitofp i64 f32
= a6 void | uitofp i64 f64
= a7 void | fp_to_fp f8E4M3FN f16
= a8 void | fp_to_fp f8E4M3FN bf16
= a9 void | fp_to_fp f8E4M3FN f32
= ba void | fp_to_fp f8E5M2 f16
= bb void | fp_to_fp f8E5M2 bf16
= bc void | fp_to_fp f8E5M2 f32
= bd void | extf f16 f32;fptosi f32 i8
= be void | extf f16 f32;fptosi f32 i16
= bf void | extf f16 f32;fptosi f32 i32
= bg void | extf f16 f32;fptosi f32 i64
= bh void | extf f16 f32;fptoui f32 i8
= bi void | extf f16 f32;fptoui f32 i16
= bj void | extf f16 f32;fptoui f32 i32
= bk void | extf f16 f32;fptoui f32 i64
= bl void | fp_to_fp f16 f8E4M3FN rtne
= bm void | fp_to_fp f16 f8E5M2 rtne
= bn void | extf f16 f32;truncf f32 bf16
= bo void | extf f16 f32
= bp void | extf f16 f32;extf f32 f64
= bq void | extf bf16 f32;fptosi f32 i8
= br void | extf bf16 f32;fptosi f32 i16
= bs void | extf bf16 f32;fptosi f32 i32
= bt void | extf bf16 f32;fptosi f32 i64
= bu void | extf bf16 f32;fptoui f32 i8
= bv void | extf bf16 f32;fptoui f32 i16
= bw void | extf bf16 f32;fptoui f32 i32
= bx void | extf bf16 f32;fptoui f32 i64
= by void | fp_to_fp bf16 f8E4M3FN rtne
= bz void | fp_to_fp bf16 f8E5M2 rtne
= bA void | extf bf16 f32;truncf f32 f16
= bB void | extf bf16 f32
= bC void | extf bf16 f32;extf f32 f64
= bD void | fptosi f32 i8
= bE void | fptosi f32 i16
= bF void | fptosi f32 i32
= bG void | fptosi f32 i64
= bH void | fptoui f32 i8
= bI void | fptoui f32 i16
= bJ void | fptoui f32 i32
= bK void | fptoui f32 i64
= bL void | fp_to_fp f32 f8E4M3FN rtne
= bM void | fp_to_fp f32 f8E5M2 rtne
= bN void | truncf f32 f16
= bO void | truncf f32 bf16
= bP void | extf f32 f64
= bQ void | fptosi f64 i8
= bR void | fptosi f64 i16
= bS void | fptosi f64 i32
= bT void | fptosi f64 i64
= bU void | fptoui f64 i8
= bV void | fptoui f64 i16
= bW void | fptoui f64 i32
= bX void | fptoui f64 i64
= bY void | truncf f64 f16
= bZ void | truncf f64 bf16
= b0 void | truncf f64 f32
> int1 --aaabacadaaabacad----aeafagah
> int8 --aiajakalaiajakal----amanaoap
> int16 --aqaiarasaqaiaras----atauavaw
> int32 --axayaiazaxayaiaz----aAaBaCaD
> int64 --aEaFaGaiaEaFaGai----aHaIaJaK
> uint8 --aiaLaMaNaiaLaMaN----aOaPaQaR
> uint16 --aqaiaSaTaqaiaSaT----aUaVaWaX
> uint32 --axayaiaYaxayaiaY----aZa0a1a2
> uint64 --aEaFaGaiaEaFaGai----a3a4a5a6
> fp8e4nv ------------------ai!!a7a8a9!!
> fp8e5 ------------------!!aibabbbc!!
> fp16 --bdbebfbgbhbibjbkblbmaibnbobp
> bf16 --bqbrbsbtbubvbwbxbybzbAaibBbC
> fp32 --bDbEbFbGbHbIbJbKbLbMbNbOaibP
> fp64 --bQbRbSbTbUbVbWbX!!!!bYbZb0ai
# descriptor_atomic_add
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a void
> int1 ---------------
> int8 ---------------
> int16 ---------------
> int32 ---a---a-------
> int64 --------a------
> uint8 ---------------
> uint16 ---------------
> uint32 ---a---a-------
> uint64 --------a------
> fp8e4nv ---------------
> fp8e5 ---------------
> fp16 -----------a---
> bf16 ------------a--
> fp32 -------------a-
> fp64 ---------------
# reduce
| sum max min max_indices min_indices max_index argmax argmin cumsum cumprod xor_sum reduce_or softmax sort topk_all topk histogram gather_index flip zeros_like trans
= a uint32
= b int32
= c int1
= d fp32 | gather f32
= e int8
= f int16
= g int32 | histogram i32
= h int64
= i uint8
= j uint16
= k uint64
= l fp32
= m fp8e4nv
= n fp8e5
= o fp16
= p bf16
= q fp64
> int1 abbccbbbaccc-ccb!dccc
> int8 bbbeebbbbeee-eeb!deee
> int16 bbbffbbbbfff-ffb!dfff
> int32 bbbbbbbbbbbb-bbbgdbbb
> int64 hhhhhbbbhhhh-hhh!dhhh
> uint8 abbiibbbaiii-iib!diii
> uint16 abbjjbbbajjj-jjb!djjj
> uint32 aaaaabbbaaaa-aaagdaaa
> uint64 kkkkkbbbkkkk-kkk!dkkk
> fp8e4nv !ll!!!!!!!--l!!!--mmm
> fp8e5 !ll!!!!!!!--l!!!--nnn
> fp16 olloobbboo--lool--ooo
> bf16 pllllbbbll--lppl--ppp
> fp32 lllllbbbll--llll--lll
> fp64 qqqqqbbbqq--qqqq--qqq
# sum_dtype
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a int1
= b int8
= c int16
= d int32
= e int64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp16
= k bf16
= l fp32
= m fp64
> int1 abcdefghi--jklm
> int8 abcdefghi--jklm
> int16 abcdefghi--jklm
> int32 abcdefghi--jklm
> int64 abcdefghi--jklm
> uint8 abcdefghi--jklm
> uint16 abcdefghi--jklm
> uint32 abcdefghi--jklm
> uint64 abcdefghi--jklm
> fp8e4nv ---------!!jkl!
> fp8e5 ---------!!jkl!
> fp16 abcdefghi!!jklm
> bf16 abcdefghi!!jklm
> fp32 abcdefghi!!jklm
> fp64 abcdefghi!!jklm
# cumsum_dtype
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a int1
= b int8
= c int16
= d int32
= e int64
= f uint8
= g uint16
= h uint32
= i uint64
= j fp16
= k bf16
= l fp32
= m fp64
> int1 abcdefghi--jklm
> int8 abcdefghi--jklm
> int16 abcdefghi--jklm
> int32 abcdefghi--jklm
> int64 abcdefghi--jklm
> uint8 abcdefghi--jklm
> uint16 abcdefghi--jklm
> uint32 abcdefghi--jklm
> uint64 abcdefghi--jklm
> fp8e4nv ---------!!jkl!
> fp8e5 ---------!!jkl!
> fp16 abcdefghi!!jklm
> bf16 abcdefghi!!jklm
> fp32 abcdefghi!!jklm
> fp64 abcdefghi!!jklm
# dot
| int1,default, int8,default, int16,default, int32,default, int64,default, uint8,default, uint16,default, uint32,default, uint64,default, fp8e4nv,default, fp8e5,default, fp16,default, bf16,default, fp32,default, fp64,default, same,fp16, same,bf16, same,fp32, same,fp64, same,int32, same,default,fp16 same,default,bf16 same,default,fp32 same,default,fp64 same,default,int32 same,fp16,fp16 same,fp16,bf16 same,fp16,fp32 same,fp16,fp64 same,fp16,int32 same,fp32,fp16 same,fp32,bf16 same,fp32,fp32 same,fp32,fp64 same,fp32,int32 same,fp64,fp16 same,fp64,bf16 same,fp64,fp32 same,fp64,fp64 same,fp64,int32 same,int32,fp16 same,int32,bf16 same,int32,fp32 same,int32,fp64 same,int32,int32
= a int32 | dot i8
= b fp32 | dot f8E4M3FN
= c fp16 | dot f8E4M3FN
= d fp32 | dot f8E5M2
= e fp16 | dot f8E5M2
= f fp32 | dot f16
= g fp16 | dot f16
= h fp32 | dot bf16
= i fp32 | dot f32
= j fp64 | dot f64
> int1 ---------------------------------------------
> int8 -a-------------aaaaa--!--!------!-----!-----a
> int16 ---------------------------------------------
> int32 ---------------------------------------------
> int64 ---------------------------------------------
> uint8 ---------------------------------------------
> uint16 ---------------------------------------------
> uint32 ---------------------------------------------
> uint64 ---------------------------------------------
> fp8e4nv ---------bb----c-b----b--c------b-----!-----!
> fp8e5 ---------dd----e-d----d--e------d-----!-----!
> fp16 -----------f---g-f----f--g------f-----!-----!
> bf16 ------------h--h-hhh--h--!------h-----!-----!
> fp32 -------------i-i-iii--i--!------i-----!-----!
> fp64 --------------jj-jjj--!--!------!-----j-----!
# cat
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a int1 | cat i1
= b int8 | cat i8
= c int16 | cat i16
= d int32 | cat i32
= e int64 | cat i64
= f uint8 | cat i8
= g uint16 | cat i16
= h uint32 | cat i32
= i uint64 | cat i64
= j fp8e4nv | cat f8E4M3FN
= k fp8e5 | cat f8E5M2
= l fp16 | cat f16
= m bf16 | cat bf16
= n fp32 | cat f32
= o fp64 | cat f64
> int1 a--------------
> int8 -b---b---------
> int16 --c---c--------
> int32 ---d---d-------
> int64 ----e---e------
> uint8 -f---f---------
> uint16 --g---g--------
> uint32 ---h---h-------
> uint64 ----i---i------
> fp8e4nv ---------j-----
> fp8e5 ----------k----
> fp16 -----------l---
> bf16 ------------m--
> fp32 -------------n-
> fp64 --------------o
# join
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64
= a int1 | join i1
= b int8 | join i8
= c int16 | join i16
= d int32 | join i32
= e int64 | join i64
= f uint8 | join i8
= g uint16 | join i16
= h uint32 | join i32
= i uint64 | join i64
= j fp8e4nv | join f8E4M3FN
= k fp8e5 | join f8E5M2
= l fp16 | join f16
= m bf16 | join bf16
= n fp32 | join f32
= o fp64 | join f64
> int1 a--------------
> int8 -b---b---------
> int16 --c---c--------
> int32 ---d---d-------
> int64 ----e---e------
> uint8 -f---f---------
> uint16 --g---g--------
> uint32 ---h---h-------
> uint64 ----i---i------
> fp8e4nv ---------j-----
> fp8e5 ----------k----
> fp16 -----------l---
> bf16 ------------m--
> fp32 -------------n-
> fp64 --------------o
# arange
| int:8 int:16 int:9 int:7 int:2147483648 float:3fe0000000000000 int32
= a int32
> int:0 aa-----
> int:1 --a----
> int:-8 -------
> int:8 -aa----
> int:2147483648 -------
> int:1099511627776 -------
> bool:1 --a----
> float:0000000000000000 -------
> int32 -------
# range
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 *int32 *fp32 &fp32 bool:1 bool:0 int:0 int:1 int:-1 int:100 int:200 int:-200 int:40000 int:70000 int:3000000000 int:-3000000000 int:1099511627776 int:9223372036854775808 int:18446744073709551616 float:0000000000000000 float:3fe0000000000000 float:bfe0000000000000 float:37a16c262777579c float:7e37e43c8800759c none
= a int32 | extsi i1 i32;extsi i1 i32;for i32
= b int32 | extsi i1 i32;extsi i8 i32;for i32
= c int32 | extsi i1 i32;extsi i16 i32;for i32
= d int32 | extsi i1 i32;for i32
= e int64 | extsi i1 i64;extsi i32 i64;for i64
= f uint32 | extui i1 i32;for i32
= g uint64 | extui i1 i64;extui i32 i64;for i64
= h int32 | extsi i8 i32;extsi i1 i32;for i32
= i int32 | extsi i8 i32;extsi i8 i32;for i32
= j int32 | extsi i8 i32;extsi i16 i32;for i32
= k int32 | extsi i8 i32;for i32
= l int64 | extsi i8 i64;extsi i32 i64;for i64
= m uint32 | extui i8 i32;for i32
= n uint64 | extui i8 i64;extui i32 i64;for i64
= o int32 | extsi i16 i32;extsi i1 i32;for i32
= p int32 | extsi i16 i32;extsi i8 i32;for i32
= q int32 | extsi i16 i32;extsi i16 i32;for i32
= r int32 | extsi i16 i32;for i32
= s int64 | extsi i16 i64;extsi i32 i64;for i64
= t uint32 | extui i16 i32;for i32
= u uint64 | extui i16 i64;extui i32 i64;for i64
= v int32 | for i32
= w int64 | extsi i32 i64;extsi i32 i64;for i64
= x uint32 | for i32
= y uint64 | extui i32 i64;extui i32 i64;for i64
= z int64 | extsi i32 i64;for i64
= A uint64 | extui i32 i64;for i64
> int1 abcdebcfg---------aaddddddddfeeg-------
> int8 hijklijmn---------hhkkkkkkkkmlln-------
> int16 opqrspqtu---------oorrrrrrrrtssu-------
> int32 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int64 elswzlswA---------eewwwwwwwwwzzA-------
> uint8 hijklijmn---------hhkkkkkkkkmlln-------
> uint16 opqrspqtu---------oorrrrrrrrtssu-------
> uint32 fmtxwmtxy---------ffxxxxxxxxxwwy-------
> uint64 gnuyAnuyA---------ggyyyyyyyyyAAA-------
> fp8e4nv ---------------------------------------
> fp8e5 ---------------------------------------
> fp16 ---------------------------------------
> bf16 ---------------------------------------
> fp32 ---------------------------------------
> fp64 ---------------------------------------
> *int32 ---------------------------------------
> *fp32 ---------------------------------------
> &fp32 ---------------------------------------
> bool:1 abcdebcfg---------aaddddddddfeeg-------
> bool:0 abcdebcfg---------aaddddddddfeeg-------
> int:0 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:1 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:-1 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:100 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:200 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:-200 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:40000 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:70000 dkrvwkrxy---------ddvvvvvvvvxwwy-------
> int:3000000000 fmtxwmtxy---------ffxxxxxxxxxwwy-------
> int:-3000000000 elswzlswA---------eewwwwwwwwwzzA-------
> int:1099511627776 elswzlswA---------eewwwwwwwwwzzA-------
> int:9223372036854775808 gnuyAnuyA---------ggyyyyyyyyyAAA-------
> int:18446744073709551616 ---------------------------------------
> float:0000000000000000 ---------------------------------------
> float:3fe0000000000000 ---------------------------------------
> float:bfe0000000000000 ---------------------------------------
> float:37a16c262777579c ---------------------------------------
> float:7e37e43c8800759c ---------------------------------------
> none ---------------------------------------
# range_step
| int1 int8 int16 int32 int64 uint8 uint16 uint32 uint64 fp8e4nv fp8e5 fp16 bf16 fp32 fp64 int:1 int:2 int:-1 int:-3000000000 int:3000000000 bool:1 float:3fe0000000000000
= a int32 | extsi i1 i32;extsi i1 i32;for i32
= b int32 | extsi i1 i32;extsi i8 i32;for i32
= c int32 | extsi i1 i32;extsi i16 i32;for i32
= d int32 | extsi i1 i32;for i32
= e int64 | extsi i1 i64;extsi i32 i64;for i64
= f uint32 | extui i1 i32;for i32
= g uint64 | extui i1 i64;extui i32 i64;for i64
= h int32 | extsi i1 i32;for i32;subi i32;addi i32
= i uint32 | extui i1 i32;for i32;subi i32;addi i32
= j int32 | extsi i8 i32;extsi i1 i32;for i32
= k int32 | extsi i8 i32;extsi i8 i32;for i32
= l int32 | extsi i8 i32;extsi i16 i32;for i32
= m int32 | extsi i8 i32;for i32
= n int64 | extsi i8 i64;extsi i32 i64;for i64
= o uint32 | extui i8 i32;for i32
= p uint64 | extui i8 i64;extui i32 i64;for i64
= q int32 | extsi i8 i32;for i32;subi i32;addi i32
= r uint32 | extui i8 i32;for i32;subi i32;addi i32
= s int32 | extsi i16 i32;for i32
= t int32 | for i32
= u int64 | extsi i32 i64;extsi i32 i64;for i64
= v uint32 | for i32
= w uint64 | extui i32 i64;extui i32 i64;for i64
= x int32 | for i32;subi i32;addi i32
= y uint32 | for i32;subi i32;addi i32
= z uint32 | extui i16 i32;for i32
= A int64 | extsi i32 i64;extsi i1 i64;for i64
= B int64 | extsi i32 i64;extsi i8 i64;for i64
= C int64 | extsi i32 i64;extsi i16 i64;for i64
= D int64 | extsi i32 i64;for i64
= E uint64 | extui i32 i64;for i64
= F int64 | extsi i32 i64;extsi i32 i64;for i64;subi i64;addi i64
= G uint64 | extui i32 i64;extui i1 i64;for i64
= H uint64 | extui i32 i64;extui i8 i64;for i64
= I uint64 | extui i32 i64;extui i16 i64;for i64
= J uint64 | extui i32 i64;extui i32 i64;for i64;subi i64;addi i64
> int1 abcdebcfg------ddhifa-
> int8 jklmnklop------mmqroj-
> uint8 jklmnklop------mmqroj-
> int32 dmstumsvw------ttxyvd-
> uint32 fozvuozvw------vvyyvf-
> int64 ABCuDBCuE------uuFFuA-
> uint64 GHIwEHIwE------wwJJwG-
> fp32 ----------------------
> int:0 dmstumsvw------ttxyvd-
> int:3000000000 fozvuozvw------vvyyvf-
# static_range
| int32 int:0 int:3 float:3fe0000000000000
= a K int:1
> int32 ----
> bool:1 -aa-
> int:0 -aa-
> int:4 -aa-
> float:3fe0000000000000 ----
# branch
| unset,unset unset,int32 unset,uint32 unset,int64 unset,fp32 unset,*fp32 unset,*int32 unset,none unset,dtype unset,int:5 unset,int:7 unset,(int32,fp32) unset,(uint32,fp32) unset,(int64,fp32) int32,unset int32,int32 int32,uint32 int32,int64 int32,fp32 int32,*fp32 int32,*int32 int32,none int32,dtype int32,int:5 int32,int:7 int32,(int32,fp32) int32,(uint32,fp32) int32,(int64,fp32) uint32,unset uint32,int32 uint32,uint32 uint32,int64 uint32,fp32 uint32,*fp32 uint32,*int32 uint32,none uint32,dtype uint32,int:5 uint32,int:7 uint32,(int32,fp32) uint32,(uint32,fp32) uint32,(int64,fp32) int64,unset int64,int32 int64,uint32 int64,int64 int64,fp32 int64,*fp32 int64,*int32 int64,none int64,dtype int64,int:5 int64,int:7 int64,(int32,fp32) int64,(uint32,fp32) int64,(int64,fp32) fp32,unset fp32,int32 fp32,uint32 fp32,int64 fp32,fp32 fp32,*fp32 fp32,*int32 fp32,none fp32,dtype fp32,int:5 fp32,int:7 fp32,(int32,fp32) fp32,(uint32,fp32) fp32,(int64,fp32) *fp32,unset *fp32,int32 *fp32,uint32 *fp32,int64 *fp32,fp32 *fp32,*fp32 *fp32,*int32 *fp32,none *fp32,dtype *fp32,int:5 *fp32,int:7 *fp32,(int32,fp32) *fp32,(uint32,fp32) *fp32,(int64,fp32) *int32,unset *int32,int32 *int32,uint32 *int32,int64 *int32,fp32 *int32,*fp32 *int32,*int32 *int32,none *int32,dtype *int32,int:5 *int32,int:7 *int32,(int32,fp32) *int32,(uint32,fp32) *int32,(int64,fp32) none,unset none,int32 none,uint32 none,int64 none,fp32 none,*fp32 none,*int32 none,none none,dtype none,int:5 none,int:7 none,(int32,fp32) none,(uint32,fp32) none,(int64,fp32) dtype,unset dtype,int32 dtype,uint32 dtype,int64 dtype,fp32 dtype,*fp32 dtype,*int32 dtype,none dtype,dtype dtype,int:5 dtype,int:7 dtype,(int32,fp32) dtype,(uint32,fp32) dtype,(int64,fp32) int:5,unset int:5,int32 int:5,uint32 int:5,int64 int:5,fp32 int:5,*fp32 int:5,*int32 int:5,none int:5,dtype int:5,int:5 int:5,int:7 int:5,(int32,fp32) int:5,(uint32,fp32) int:5,(int64,fp32) int:7,unset int:7,int32 int:7,uint32 int:7,int64 int:7,fp32 int:7,*fp32 int:7,*int32 int:7,none int:7,dtype int:7,int:5 int:7,int:7 int:7,(int32,fp32) int:7,(uint32,fp32) int:7,(int64,fp32) (int32,fp32),unset (int32,fp32),int32 (int32,fp32),uint32 (int32,fp32),int64 (int32,fp32),fp32 (int32,fp32),*fp32 (int32,fp32),*int32 (int32,fp32),none (int32,fp32),dtype (int32,fp32),int:5 (int32,fp32),int:7 (int32,fp32),(int32,fp32) (int32,fp32),(uint32,fp32) (int32,fp32),(int64,fp32) (uint32,fp32),unset (uint32,fp32),int32 (uint32,fp32),uint32 (uint32,fp32),int64 (uint32,fp32),fp32 (uint32,fp32),*fp32 (uint32,fp32),*int32 (uint32,fp32),none (uint32,fp32),dtype (uint32,fp32),int:5 (uint32,fp32),int:7 (uint32,fp32),(int32,fp32) (uint32,fp32),(uint32,fp32) (uint32,fp32),(int64,fp32) (int64,fp32),unset (int64,fp32),int32 (int64,fp32),uint32 (int64,fp32),int64 (int64,fp32),fp32 (int64,fp32),*fp32 (int64,fp32),*int32 (int64,fp32),none (int64,fp32),dtype (int64,fp32),int:5 (int64,fp32),int:7 (int64,fp32),(int32,fp32) (int64,fp32),(uint32,fp32) (int64,fp32),(int64,fp32)
= a int32
= b uint32
= c int64
= d fp32
= e *fp32
= f *int32
= g (int32, fp32)
= h (uint32, fp32)
= i (int64, fp32)
= j none
= k dtype:fp32
= l K int:5
= m K none
> unset ---------------a-------aa-----b--------------c--------------d--------------e--------------f------------------------------------a-------aa----a-------aa--------------g--------------h--------------i
> int32 aa-------aa---aa-------aa--------------------------------------------------e--------------f-----------------------------------aa-------aa---aa-------aa---------------------------------------------
> uint32 b-b-------------------------b-b--------------------------------------------e--------------f---------------------------------------------------------------------------------------------------------
> int64 c--c--------------------------------------c--c-----------------------------e--------------f---------------------------------------------------------------------------------------------------------
> fp32 d---d---------------------------------------------------d---d--------------e--------------f---------------------------------------------------------------------------------------------------------
> *fp32 e----e----------------------------------------------------------------e----e--------------f---------------------------------------------------------------------------------------------------------
> *int32 f-----f--------------------------------------------------------------------e--------f-----f---------------------------------------------------------------------------------------------------------
> none jjjjjjjjjjjjjjja-------aa---j-b-----------j--c----------j---d---------j----e--------j-----f-------j-------------j-------------ja-------aa---ja-------aa---j----------g--j-----------h-j------------i
> dtype kkkkkkkkkkkkkkka-------aa---k-b-----------k--c----------k---d---------k----e--------k-----f-------k-------------k-------------ka-------aa---ka-------aa---k----------g--k-----------h-k------------i
> int:5 aa-------aa---aa-------aa--------------------------------------------------e--------------f-----------------------------------aa-------aa---aa-------aa---------------------------------------------
> int:7 aa-------aa---aa-------aa--------------------------------------------------e--------------f-----------------------------------aa-------aa---aa-------aa---------------------------------------------
> constexpr:5 l--------------------------------------------------------------------------e--------------f---------------------------------------------------------------------------------------------------------
> constexpr:none m--------------------------------------------------------------------------e--------------f---------------------------------------------------------------------------------------------------------
> int32,fp32 g----------g---------------------------------------------------------------e--------------f---------------------------------------------------------------g----------g------------------------------
> uint32,fp32 h-----------h--------------------------------------------------------------e--------------f-----------------------------------------------------------------------------h-----------h---------------
> int64,fp32 i------------i-------------------------------------------------------------e--------------f-------------------------------------------------------------------------------------------i------------i
# loop_for
| unset int32 uint32 int64 fp32 *fp32 *int32 none dtype int:5 int:7 int32,fp32 uint32,fp32 int64,fp32
= a int32
= b uint32
= c int64
= d fp32
= e *fp32
= f *int32
= g none
= h dtype:fp32
= i K int:5
= j K none
= k (int32, fp32)
= l (uint32, fp32)
= m (int64, fp32)
> unset --------------
> int32 aa-------aa---
> uint32 b-b-----------
> int64 c--c----------
> fp32 d---d---------
> *fp32 e----e--------
> *int32 f-----f-------
> none g-------------
> dtype h-------------
> int:5 aa-------aa---
> int:7 aa-------aa---
> constexpr:5 i-------------
> constexpr:none j-------------
> int32,fp32 k----------kk-
> uint32,fp32 l----------ll-
> int64,fp32 m------------m
# loop_while
| unset int32 uint32 int64 fp32 *fp32 *int32 none dtype int:5 int:7 int32,fp32 uint32,fp32 int64,fp32
= a int32
= b uint32
= c int64
= d fp32
= e *fp32
= f *int32
= g none
= h dtype:fp32
= i K int:5
= j K none
= k (int32, fp32)
= l (uint32, fp32)
= m (int64, fp32)
> unset --------------
> int32 aa-------aa---
> uint32 b-b-----------
> int64 c--c----------
> fp32 d---d---------
> *fp32 e----e--------
> *int32 f-----f-------
> none g-------------
> dtype h-------------
> int:5 aa-------aa---
> int:7 aa-------aa---
> constexpr:5 i-------------
> constexpr:none j-------------
> int32,fp32 k----------kk-
> uint32,fp32 l----------ll-
> int64,fp32 m------------m
# bool_and3
| bool:1 bool:0 int:0 int:3 float:0000000000000000 none str: str:ab dtype int:1,int:2 int1 int32 *fp32 bad
= a K bool:1
= b K bool:0
= c K int:0
= d K int:3
= e K float:0000000000000000
= f K none
= g K str:
= h K str:ab
= i dtype:fp32
= j (K int:1, K int:2)
= k int1
= l int32
= m *fp32
= n int1 | andi i1
= o int1 | ptr_to_int *f32 i64;cmpi.ne i64;andi i1
= p int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;andi i1
= q int1 | andi i1;andi i1
= r int1 | ptr_to_int *f32 i64;cmpi.ne i64;andi i1;andi i1
= s int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;andi i1;andi i1
= t int1 | andi i1;ptr_to_int *f32 i64;cmpi.ne i64;andi i1
= u int1 | ptr_to_int *f32 i64;cmpi.ne i64;andi i1;ptr_to_int *f32 i64;cmpi.ne i64;andi i1
= v int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;andi i1;ptr_to_int *f32 i64;cmpi.ne i64;andi i1
> bool:1,bool:1 abcdefghijklm-
> bool:1,bool:0 bbbbbbbbbbbbbb
> bool:1,int:0 cccccccccccccc
> bool:1,int:3 abcdefghijklm-
> bool:1,float:0000000000000000 eeeeeeeeeeeeee
> bool:1,none ffffffffffffff
> bool:1,str: gggggggggggggg
> bool:1,str:ab abcdefghijklm-
> bool:1,dtype abcdefghijklm-
> bool:1,(int:1,int:2) abcdefghijklm-
> bool:1,int1 kbckefgkkkn-o-
> bool:1,int32 lbclefglll----
> bool:1,*fp32 mbcmefgmmmo-p-
> bool:1,bad --------------
> bool:0,bool:1 bbbbbbbbbbbbbb
> bool:0,bool:0 bbbbbbbbbbbbbb
> bool:0,int:0 bbbbbbbbbbbbbb
> bool:0,int:3 bbbbbbbbbbbbbb
> bool:0,float:0000000000000000 bbbbbbbbbbbbbb
> bool:0,none bbbbbbbbbbbbbb
> bool:0,str: bbbbbbbbbbbbbb
> bool:0,str:ab bbbbbbbbbbbbbb
> bool:0,dtype bbbbbbbbbbbbbb
> bool:0,(int:1,int:2) bbbbbbbbbbbbbb
> bool:0,int1 bbbbbbbbbbbbbb
> bool:0,int32 bbbbbbbbbbbbbb
> bool:0,*fp32 bbbbbbbbbbbbbb
> bool:0,bad bbbbbbbbbbbbbb
> int:0,bool:1 cccccccccccccc
> int:0,bool:0 cccccccccccccc
> int:0,int:0 cccccccccccccc
> int:0,int:3 cccccccccccccc
> int:0,float:0000000000000000 cccccccccccccc
> int:0,none cccccccccccccc
> int:0,str: cccccccccccccc
> int:0,str:ab cccccccccccccc
> int:0,dtype cccccccccccccc
> int:0,(int:1,int:2) cccccccccccccc
> int:0,int1 cccccccccccccc
> int:0,int32 cccccccccccccc
> int:0,*fp32 cccccccccccccc
> int:0,bad cccccccccccccc
> int:3,bool:1 abcdefghijklm-
> int:3,bool:0 bbbbbbbbbbbbbb
> int:3,int:0 cccccccccccccc
> int:3,int:3 abcdefghijklm-
> int:3,float:0000000000000000 eeeeeeeeeeeeee
> int:3,none ffffffffffffff
> int:3,str: gggggggggggggg
> int:3,str:ab abcdefghijklm-
> int:3,dtype abcdefghijklm-
> int:3,(int:1,int:2) abcdefghijklm-
> int:3,int1 kbckefgkkkn-o-
> int:3,int32 lbclefglll----
> int:3,*fp32 mbcmefgmmmo-p-
> int:3,bad --------------
> float:0000000000000000,bool:1 eeeeeeeeeeeeee
> float:0000000000000000,bool:0 eeeeeeeeeeeeee
> float:0000000000000000,int:0 eeeeeeeeeeeeee
> float:0000000000000000,int:3 eeeeeeeeeeeeee
> float:0000000000000000,float:0000000000000000 eeeeeeeeeeeeee
> float:0000000000000000,none eeeeeeeeeeeeee
> float:0000000000000000,str: eeeeeeeeeeeeee
> float:0000000000000000,str:ab eeeeeeeeeeeeee
> float:0000000000000000,dtype eeeeeeeeeeeeee
> float:0000000000000000,(int:1,int:2) eeeeeeeeeeeeee
> float:0000000000000000,int1 eeeeeeeeeeeeee
> float:0000000000000000,int32 eeeeeeeeeeeeee
> float:0000000000000000,*fp32 eeeeeeeeeeeeee
> float:0000000000000000,bad eeeeeeeeeeeeee
> none,bool:1 ffffffffffffff
> none,bool:0 ffffffffffffff
> none,int:0 ffffffffffffff
> none,int:3 ffffffffffffff
> none,float:0000000000000000 ffffffffffffff
> none,none ffffffffffffff
> none,str: ffffffffffffff
> none,str:ab ffffffffffffff
> none,dtype ffffffffffffff
> none,(int:1,int:2) ffffffffffffff
> none,int1 ffffffffffffff
> none,int32 ffffffffffffff
> none,*fp32 ffffffffffffff
> none,bad ffffffffffffff
> str:,bool:1 gggggggggggggg
> str:,bool:0 gggggggggggggg
> str:,int:0 gggggggggggggg
> str:,int:3 gggggggggggggg
> str:,float:0000000000000000 gggggggggggggg
> str:,none gggggggggggggg
> str:,str: gggggggggggggg
> str:,str:ab gggggggggggggg
> str:,dtype gggggggggggggg
> str:,(int:1,int:2) gggggggggggggg
> str:,int1 gggggggggggggg
> str:,int32 gggggggggggggg
> str:,*fp32 gggggggggggggg
> str:,bad gggggggggggggg
> str:ab,bool:1 abcdefghijklm-
> str:ab,bool:0 bbbbbbbbbbbbbb
> str:ab,int:0 cccccccccccccc
> str:ab,int:3 abcdefghijklm-
> str:ab,float:0000000000000000 eeeeeeeeeeeeee
> str:ab,none ffffffffffffff
> str:ab,str: gggggggggggggg
> str:ab,str:ab abcdefghijklm-
> str:ab,dtype abcdefghijklm-
> str:ab,(int:1,int:2) abcdefghijklm-
> str:ab,int1 kbckefgkkkn-o-
> str:ab,int32 lbclefglll----
> str:ab,*fp32 mbcmefgmmmo-p-
> str:ab,bad --------------
> dtype,bool:1 abcdefghijklm-
> dtype,bool:0 bbbbbbbbbbbbbb
> dtype,int:0 cccccccccccccc
> dtype,int:3 abcdefghijklm-
> dtype,float:0000000000000000 eeeeeeeeeeeeee
> dtype,none ffffffffffffff
> dtype,str: gggggggggggggg
> dtype,str:ab abcdefghijklm-
> dtype,dtype abcdefghijklm-
> dtype,(int:1,int:2) abcdefghijklm-
> dtype,int1 kbckefgkkkn-o-
> dtype,int32 lbclefglll----
> dtype,*fp32 mbcmefgmmmo-p-
> dtype,bad --------------
> (int:1,int:2),bool:1 abcdefghijklm-
> (int:1,int:2),bool:0 bbbbbbbbbbbbbb
> (int:1,int:2),int:0 cccccccccccccc
> (int:1,int:2),int:3 abcdefghijklm-
> (int:1,int:2),float:0000000000000000 eeeeeeeeeeeeee
> (int:1,int:2),none ffffffffffffff
> (int:1,int:2),str: gggggggggggggg
> (int:1,int:2),str:ab abcdefghijklm-
> (int:1,int:2),dtype abcdefghijklm-
> (int:1,int:2),(int:1,int:2) abcdefghijklm-
> (int:1,int:2),int1 kbckefgkkkn-o-
> (int:1,int:2),int32 lbclefglll----
> (int:1,int:2),*fp32 mbcmefgmmmo-p-
> (int:1,int:2),bad --------------
> int1,bool:1 kbckefgkkkn-o-
> int1,bool:0 bbbbbbbbbbbbbb
> int1,int:0 cccccccccccccc
> int1,int:3 kbckefgkkkn-o-
> int1,float:0000000000000000 eeeeeeeeeeeeee
> int1,none ffffffffffffff
> int1,str: gggggggggggggg
> int1,str:ab kbckefgkkkn-o-
> int1,dtype kbckefgkkkn-o-
> int1,(int:1,int:2) kbckefgkkkn-o-
> int1,int1 nbcnefgnnnq-r-
> int1,int32 -bc-efg-------
> int1,*fp32 obcoefgooor-s-
> int1,bad --------------
> int32,bool:1 lbclefglll----
> int32,bool:0 bbbbbbbbbbbbbb
> int32,int:0 cccccccccccccc
> int32,int:3 lbclefglll----
> int32,float:0000000000000000 eeeeeeeeeeeeee
> int32,none ffffffffffffff
> int32,str: gggggggggggggg
> int32,str:ab lbclefglll----
> int32,dtype lbclefglll----
> int32,(int:1,int:2) lbclefglll----
> int32,int1 -bc-efg-------
> int32,int32 -bc-efg-------
> int32,*fp32 -bc-efg-------
> int32,bad --------------
> *fp32,bool:1 mbcmefgmmmo-p-
> *fp32,bool:0 bbbbbbbbbbbbbb
> *fp32,int:0 cccccccccccccc
> *fp32,int:3 mbcmefgmmmo-p-
> *fp32,float:0000000000000000 eeeeeeeeeeeeee
> *fp32,none ffffffffffffff
> *fp32,str: gggggggggggggg
> *fp32,str:ab mbcmefgmmmo-p-
> *fp32,dtype mbcmefgmmmo-p-
> *fp32,(int:1,int:2) mbcmefgmmmo-p-
> *fp32,int1 obcoefgooot-u-
> *fp32,int32 -bc-efg-------
> *fp32,*fp32 pbcpefgpppu-v-
> *fp32,bad --------------
> bad,bool:1 --------------
> bad,bool:0 --------------
> bad,int:0 --------------
> bad,int:3 --------------
> bad,float:0000000000000000 --------------
> bad,none --------------
> bad,str: --------------
> bad,str:ab --------------
> bad,dtype --------------
> bad,(int:1,int:2) --------------
> bad,int1 --------------
> bad,int32 --------------
> bad,*fp32 --------------
> bad,bad --------------
# bool_or3
| bool:1 bool:0 int:0 int:3 float:0000000000000000 none str: str:ab dtype int:1,int:2 int1 int32 *fp32 bad
= a K bool:1
= b K bool:0
= c K int:0
= d K int:3
= e K float:0000000000000000
= f K none
= g K str:
= h K str:ab
= i dtype:fp32
= j (K int:1, K int:2)
= k int1
= l int32
= m *fp32
= n int1 | ori i1
= o int1 | ptr_to_int *f32 i64;cmpi.ne i64;ori i1
= p int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;ori i1
= q int1 | ori i1;ori i1
= r int1 | ptr_to_int *f32 i64;cmpi.ne i64;ori i1;ori i1
= s int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;ori i1;ori i1
= t int1 | ori i1;ptr_to_int *f32 i64;cmpi.ne i64;ori i1
= u int1 | ptr_to_int *f32 i64;cmpi.ne i64;ori i1;ptr_to_int *f32 i64;cmpi.ne i64;ori i1
= v int1 | ptr_to_int *f32 i64;cmpi.ne i64;ptr_to_int *f32 i64;cmpi.ne i64;ori i1;ptr_to_int *f32 i64;cmpi.ne i64;ori i1
> bool:1,bool:1 aaaaaaaaaaaaaa
> bool:1,bool:0 aaaaaaaaaaaaaa
> bool:1,int:0 aaaaaaaaaaaaaa
> bool:1,int:3 aaaaaaaaaaaaaa
> bool:1,float:0000000000000000 aaaaaaaaaaaaaa
> bool:1,none aaaaaaaaaaaaaa
> bool:1,str: aaaaaaaaaaaaaa
> bool:1,str:ab aaaaaaaaaaaaaa
> bool:1,dtype aaaaaaaaaaaaaa
> bool:1,(int:1,int:2) aaaaaaaaaaaaaa
> bool:1,int1 aaaaaaaaaaaaaa
> bool:1,int32 aaaaaaaaaaaaaa
> bool:1,*fp32 aaaaaaaaaaaaaa
> bool:1,bad aaaaaaaaaaaaaa
> bool:0,bool:1 aaaaaaaaaaaaaa
> bool:0,bool:0 abcdefghijklm-
> bool:0,int:0 abcdefghijklm-
> bool:0,int:3 dddddddddddddd
> bool:0,float:0000000000000000 abcdefghijklm-
> bool:0,none abcdefghijklm-
> bool:0,str: abcdefghijklm-
> bool:0,str:ab hhhhhhhhhhhhhh
> bool:0,dtype iiiiiiiiiiiiii
> bool:0,(int:1,int:2) jjjjjjjjjjjjjj
> bool:0,int1 akkdkkkhijn-o-
> bool:0,int32 alldlllhij----
> bool:0,*fp32 ammdmmmhijo-p-
> bool:0,bad --------------
> int:0,bool:1 aaaaaaaaaaaaaa
> int:0,bool:0 abcdefghijklm-
> int:0,int:0 abcdefghijklm-
> int:0,int:3 dddddddddddddd
> int:0,float:0000000000000000 abcdefghijklm-
> int:0,none abcdefghijklm-
> int:0,str: abcdefghijklm-
> int:0,str:ab hhhhhhhhhhhhhh
> int:0,dtype iiiiiiiiiiiiii
> int:0,(int:1,int:2) jjjjjjjjjjjjjj
> int:0,int1 akkdkkkhijn-o-
> int:0,int32 alldlllhij----
> int:0,*fp32 ammdmmmhijo-p-
> int:0,bad --------------
> int:3,bool:1 dddddddddddddd
> int:3,bool:0 dddddddddddddd
> int:3,int:0 dddddddddddddd
> int:3,int:3 dddddddddddddd
> int:3,float:0000000000000000 dddddddddddddd
> int:3,none dddddddddddddd
> int:3,str: dddddddddddddd
> int:3,str:ab dddddddddddddd
> int:3,dtype dddddddddddddd
> int:3,(int:1,int:2) dddddddddddddd
> int:3,int1 dddddddddddddd
> int:3,int32 dddddddddddddd
> int:3,*fp32 dddddddddddddd
> int:3,bad dddddddddddddd
> float:0000000000000000,bool:1 aaaaaaaaaaaaaa
> float:0000000000000000,bool:0 abcdefghijklm-
> float:0000000000000000,int:0 abcdefghijklm-
> float:0000000000000000,int:3 dddddddddddddd
> float:0000000000000000,float:0000000000000000 abcdefghijklm-
> float:0000000000000000,none abcdefghijklm-
> float:0000000000000000,str: abcdefghijklm-
> float:0000000000000000,str:ab hhhhhhhhhhhhhh
> float:0000000000000000,dtype iiiiiiiiiiiiii
> float:0000000000000000,(int:1,int:2) jjjjjjjjjjjjjj
> float:0000000000000000,int1 akkdkkkhijn-o-
> float:0000000000000000,int32 alldlllhij----
> float:0000000000000000,*fp32 ammdmmmhijo-p-
> float:0000000000000000,bad --------------
> none,bool:1 aaaaaaaaaaaaaa
> none,bool:0 abcdefghijklm-
> none,int:0 abcdefghijklm-
> none,int:3 dddddddddddddd
> none,float:0000000000000000 abcdefghijklm-
> none,none abcdefghijklm-
> none,str: abcdefghijklm-
> none,str:ab hhhhhhhhhhhhhh
> none,dtype iiiiiiiiiiiiii
> none,(int:1,int:2) jjjjjjjjjjjjjj
> none,int1 akkdkkkhijn-o-
> none,int32 alldlllhij----
> none,*fp32 ammdmmmhijo-p-
> none,bad --------------
> str:,bool:1 aaaaaaaaaaaaaa
> str:,bool:0 abcdefghijklm-
> str:,int:0 abcdefghijklm-
> str:,int:3 dddddddddddddd
> str:,float:0000000000000000 abcdefghijklm-
> str:,none abcdefghijklm-
> str:,str: abcdefghijklm-
> str:,str:ab hhhhhhhhhhhhhh
> str:,dtype iiiiiiiiiiiiii
> str:,(int:1,int:2) jjjjjjjjjjjjjj
> str:,int1 akkdkkkhijn-o-
> str:,int32 alldlllhij----
> str:,*fp32 ammdmmmhijo-p-
> str:,bad --------------
> str:ab,bool:1 hhhhhhhhhhhhhh
> str:ab,bool:0 hhhhhhhhhhhhhh
> str:ab,int:0 hhhhhhhhhhhhhh
> str:ab,int:3 hhhhhhhhhhhhhh
> str:ab,float:0000000000000000 hhhhhhhhhhhhhh
> str:ab,none hhhhhhhhhhhhhh
> str:ab,str: hhhhhhhhhhhhhh
> str:ab,str:ab hhhhhhhhhhhhhh
> str:ab,dtype hhhhhhhhhhhhhh
> str:ab,(int:1,int:2) hhhhhhhhhhhhhh
> str:ab,int1 hhhhhhhhhhhhhh
> str:ab,int32 hhhhhhhhhhhhhh
> str:ab,*fp32 hhhhhhhhhhhhhh
> str:ab,bad hhhhhhhhhhhhhh
> dtype,bool:1 iiiiiiiiiiiiii
> dtype,bool:0 iiiiiiiiiiiiii
> dtype,int:0 iiiiiiiiiiiiii
> dtype,int:3 iiiiiiiiiiiiii
> dtype,float:0000000000000000 iiiiiiiiiiiiii
> dtype,none iiiiiiiiiiiiii
> dtype,str: iiiiiiiiiiiiii
> dtype,str:ab iiiiiiiiiiiiii
> dtype,dtype iiiiiiiiiiiiii
> dtype,(int:1,int:2) iiiiiiiiiiiiii
> dtype,int1 iiiiiiiiiiiiii
> dtype,int32 iiiiiiiiiiiiii
> dtype,*fp32 iiiiiiiiiiiiii
> dtype,bad iiiiiiiiiiiiii
> (int:1,int:2),bool:1 jjjjjjjjjjjjjj
> (int:1,int:2),bool:0 jjjjjjjjjjjjjj
> (int:1,int:2),int:0 jjjjjjjjjjjjjj
> (int:1,int:2),int:3 jjjjjjjjjjjjjj
> (int:1,int:2),float:0000000000000000 jjjjjjjjjjjjjj
> (int:1,int:2),none jjjjjjjjjjjjjj
> (int:1,int:2),str: jjjjjjjjjjjjjj
> (int:1,int:2),str:ab jjjjjjjjjjjjjj
> (int:1,int:2),dtype jjjjjjjjjjjjjj
> (int:1,int:2),(int:1,int:2) jjjjjjjjjjjjjj
> (int:1,int:2),int1 jjjjjjjjjjjjjj
> (int:1,int:2),int32 jjjjjjjjjjjjjj
> (int:1,int:2),*fp32 jjjjjjjjjjjjjj
> (int:1,int:2),bad jjjjjjjjjjjjjj
> int1,bool:1 aaaaaaaaaaaaaa
> int1,bool:0 akkdkkkhijn-o-
> int1,int:0 akkdkkkhijn-o-
> int1,int:3 dddddddddddddd
> int1,float:0000000000000000 akkdkkkhijn-o-
> int1,none akkdkkkhijn-o-
> int1,str: akkdkkkhijn-o-
> int1,str:ab hhhhhhhhhhhhhh
> int1,dtype iiiiiiiiiiiiii
> int1,(int:1,int:2) jjjjjjjjjjjjjj
> int1,int1 anndnnnhijq-r-
> int1,int32 a--d---hij----
> int1,*fp32 aoodooohijr-s-
> int1,bad --------------
> int32,bool:1 aaaaaaaaaaaaaa
> int32,bool:0 alldlllhij----
> int32,int:0 alldlllhij----
> int32,int:3 dddddddddddddd
> int32,float:0000000000000000 alldlllhij----
> int32,none alldlllhij----
> int32,str: alldlllhij----
> int32,str:ab hhhhhhhhhhhhhh
> int32,dtype iiiiiiiiiiiiii
> int32,(int:1,int:2) jjjjjjjjjjjjjj
> int32,int1 a--d---hij----
> int32,int32 a--d---hij----
> int32,*fp32 a--d---hij----
> int32,bad --------------
> *fp32,bool:1 aaaaaaaaaaaaaa
> *fp32,bool:0 ammdmmmhijo-p-
> *fp32,int:0 ammdmmmhijo-p-
> *fp32,int:3 dddddddddddddd
> *fp32,float:0000000000000000 ammdmmmhijo-p-
> *fp32,none ammdmmmhijo-p-
> *fp32,str: ammdmmmhijo-p-
> *fp32,str:ab hhhhhhhhhhhhhh
> *fp32,dtype iiiiiiiiiiiiii
> *fp32,(int:1,int:2) jjjjjjjjjjjjjj
> *fp32,int1 aoodooohijt-u-
> *fp32,int32 a--d---hij----
> *fp32,*fp32 appdppphiju-v-
> *fp32,bad --------------
> bad,bool:1 --------------
> bad,bool:0 --------------
> bad,int:0 --------------
> bad,int:3 --------------
> bad,float:0000000000000000 --------------
> bad,none --------------
> bad,str: --------------
> bad,str:ab --------------
> bad,dtype --------------
> bad,(int:1,int:2) --------------
> bad,int1 --------------
> bad,int32 --------------
> bad,*fp32 --------------
> bad,bad --------------
# arms_expression
| int:1,int:1 int:1,float:4004000000000000 int:1,none int:1,str:ab int:1,dtype int:1,int32 int:1,fp32 int:1,*fp32 int:1,(int:1,fp32) int:1,bad float:4004000000000000,int:1 float:4004000000000000,float:4004000000000000 float:4004000000000000,none float:4004000000000000,str:ab float:4004000000000000,dtype float:4004000000000000,int32 float:4004000000000000,fp32 float:4004000000000000,*fp32 float:4004000000000000,(int:1,fp32) float:4004000000000000,bad none,int:1 none,float:4004000000000000 none,none none,str:ab none,dtype none,int32 none,fp32 none,*fp32 none,(int:1,fp32) none,bad str:ab,int:1 str:ab,float:4004000000000000 str:ab,none str:ab,str:ab str:ab,dtype str:ab,int32 str:ab,fp32 str:ab,*fp32 str:ab,(int:1,fp32) str:ab,bad dtype,int:1 dtype,float:4004000000000000 dtype,none dtype,str:ab dtype,dtype dtype,int32 dtype,fp32 dtype,*fp32 dtype,(int:1,fp32) dtype,bad int32,int:1 int32,float:4004000000000000 int32,none int32,str:ab int32,dtype int32,int32 int32,fp32 int32,*fp32 int32,(int:1,fp32) int32,bad fp32,int:1 fp32,float:4004000000000000 fp32,none fp32,str:ab fp32,dtype fp32,int32 fp32,fp32 fp32,*fp32 fp32,(int:1,fp32) fp32,bad *fp32,int:1 *fp32,float:4004000000000000 *fp32,none *fp32,str:ab *fp32,dtype *fp32,int32 *fp32,fp32 *fp32,*fp32 *fp32,(int:1,fp32) *fp32,bad (int:1,fp32),int:1 (int:1,fp32),float:4004000000000000 (int:1,fp32),none (int:1,fp32),str:ab (int:1,fp32),dtype (int:1,fp32),int32 (int:1,fp32),fp32 (int:1,fp32),*fp32 (int:1,fp32),(int:1,fp32) (int:1,fp32),bad bad,int:1 bad,float:4004000000000000 bad,none bad,str:ab bad,dtype bad,int32 bad,fp32 bad,*fp32 bad,(int:1,fp32) bad,bad
= a K int:1
= b K float:4004000000000000
= c K none
= d K str:ab
= e dtype:fp32
= f int32
= g fp32
= h *fp32
= i (K int:1, fp32)
> bool:1 aaaaaaaaaabbbbbbbbbbccccccccccddddddddddeeeeeeeeeeffffffffffgggggggggghhhhhhhhhhiiiiiiiiii----------
> bool:0 abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-
> int:0 abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-
> int:3 aaaaaaaaaabbbbbbbbbbccccccccccddddddddddeeeeeeeeeeffffffffffgggggggggghhhhhhhhhhiiiiiiiiii----------
> float:3fe0000000000000 ----------------------------------------------------------------------------------------------------
> none abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-abcdefghi-
> str: ----------------------------------------------------------------------------------------------------
> str:ab ----------------------------------------------------------------------------------------------------
> dtype ----------------------------------------------------------------------------------------------------
> int:1,int:2 ----------------------------------------------------------------------------------------------------
> int1 f----f-----g----g---------------------------------f----f-----g----g----------h----------------------
> int32 f----f-----g----g---------------------------------f----f-----g----g----------h----------------------
> fp32 f----f-----g----g---------------------------------f----f-----g----g----------h----------------------
> *fp32 f----f-----g----g---------------------------------f----f-----g----g----------h----------------------
> bad ----------------------------------------------------------------------------------------------------
# arms_statement
| int:1,int:1 int:1,float:4004000000000000 int:1,none int:1,str:ab int:1,dtype int:1,int32 int:1,fp32 int:1,*fp32 int:1,(int:1,fp32) int:1,bad float:4004000000000000,int:1 float:4004000000000000,float:4004000000000000 float:4004000000000000,none float:4004000000000000,str:ab float:4004000000000000,dtype float:4004000000000000,int32 float:4004000000000000,fp32 float:4004000000000000,*fp32 float:4004000000000000,(int:1,fp32) float:4004000000000000,bad none,int:1 none,float:4004000000000000 none,none none,str:ab none,dtype none,int32 none,fp32 none,*fp32 none,(int:1,fp32) none,bad str:ab,int:1 str:ab,float:4004000000000000 str:ab,none str:ab,str:ab str:ab,dtype str:ab,int32 str:ab,fp32 str:ab,*fp32 str:ab,(int:1,fp32) str:ab,bad dtype,int:1 dtype,float:4004000000000000 dtype,none dtype,str:ab dtype,dtype dtype,int32 dtype,fp32 dtype,*fp32 dtype,(int:1,fp32) dtype,bad int32,int:1 int32,float:4004000000000000 int32,none int32,str:ab int32,dtype int32,int32 int32,fp32 int32,*fp32 int32,(int:1,fp32) int32,bad fp32,int:1 fp32,float:4004000000000000 fp32,none fp32,str:ab fp32,dtype fp32,int32 fp32,fp32 fp32,*fp32 fp32,(int:1,fp32) fp32,bad *fp32,int:1 *fp32,float:4004000000000000 *fp32,none *fp32,str:ab *fp32,dtype *fp32,int32 *fp32,fp32 *fp32,*fp32 *fp32,(int:1,fp32) *fp32,bad (int:1,fp32),int:1 (int:1,fp32),float:4004000000000000 (int:1,fp32),none (int:1,fp32),str:ab (int:1,fp32),dtype (int:1,fp32),int32 (int:1,fp32),fp32 (int:1,fp32),*fp32 (int:1,fp32),(int:1,fp32) (int:1,fp32),bad bad,int:1 bad,float:4004000000000000 bad,none bad,str:ab bad,dtype bad,int32 bad,fp32 bad,*fp32 bad,(int:1,fp32) bad,bad
= a int32
= b fp32
= c none
= d dtype:fp32
= e *fp32
= f (int32, fp32)
> bool:1 aaaaaaaaaabbbbbbbbbbcccccccccc----------ddddddddddaaaaaaaaaabbbbbbbbbbeeeeeeeeeeffffffffff----------
> bool:0 abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-
> int:0 abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-
> int:3 aaaaaaaaaabbbbbbbbbbcccccccccc----------ddddddddddaaaaaaaaaabbbbbbbbbbeeeeeeeeeeffffffffff----------
> float:3fe0000000000000 ----------------------------------------------------------------------------------------------------
> none abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-abc-dabef-
> str: ----------------------------------------------------------------------------------------------------
> str:ab ----------------------------------------------------------------------------------------------------
> dtype ----------------------------------------------------------------------------------------------------
> int:1,int:2 ----------------------------------------------------------------------------------------------------
> int1 a----a-----b----b---------------------------------a----a-----b----b----------e----------f-----------
> int32 a----a-----b----b---------------------------------a----a-----b----b----------e----------f-----------
> fp32 a----a-----b----b---------------------------------a----a-----b----b----------e----------f-----------
> *fp32 a----a-----b----b---------------------------------a----a-----b----b----------e----------f-----------
> bad ----------------------------------------------------------------------------------------------------
# static_loop
| unset index fp32 bad
= a int32
= b K int:0;K int:1;K int:2;int32
= c K int:0;K int:1;K int:2;fp32
= d K int:0;int32
= e K int:0;fp32
= f K int:-1;K int:0;K int:1;int32
= g K int:-1;K int:0;K int:1;fp32
= h K int:0;K int:3;int32
= i K int:0;K int:3;fp32
= j K int:4;K int:1;int32
= k K int:4;K int:1;fp32
> int:0 aaaa
> int:3 bbc-
> bool:1 dde-
> float:3fe0000000000000 ----
> int32 ----
> none ----
> int:0,int:0 aaaa
> int:0,int:3 bbc-
> int:3,int:0 aaaa
> int:-1,int:2 ffg-
> int:2,none ----
> int:0,int:4,int:3 hhi-
> int:4,int:0,int:-3 jjk-
> int:0,int:4,int:-1 aaaa
> int:4,int:0,int:1 aaaa
> int:0,int:4,int:0 ----
> int:0,int:4,float:3fe0000000000000 ----
> int:0,int:4,int32 ----
> int:0,int:4,none ----
# after_return
| int32 bad
= a K int:1
= b K int:1;int32
> return aa
> return_in_true b-
> return_in_false b-
> nothing b-
# static_assert
| unset str:ab bad
= a K int:1
> bool:1 aaa
> bool:0 ---
> int:0 ---
> int:3 ---
> float:3fe0000000000000 ---
> none ---
> str: ---
> str:ab ---
> dtype ---
> int:1,int:2 ---
> int1 ---
> int32 ---
> fp32 ---
> *fp32 ---
> bad ---
# static_assert_debug
| unset str:ab bad
= a K int:1
> bool:1 aaa
> bool:0 ---
> int:0 ---
> int:3 ---
> float:3fe0000000000000 ---
> none ---
> str: ---
> str:ab ---
> dtype ---
> int:1,int:2 ---
> int1 ---
> int32 ---
> fp32 ---
> *fp32 ---
> bad ---
# assert
| unset str:ab bad
= a K int:1
> bool:1 aa-
> bool:0 aa-
> int:0 aa-
> int:3 aa-
> float:3fe0000000000000 aa-
> none ---
> str: ---
> str:ab ---
> dtype ---
> int:1,int:2 ---
> int1 aa-
> int32 aa-
> fp32 aa-
> *fp32 aa-
> bad ---
# assert_debug
| unset str:ab bad
= a K int:1
> bool:1 aa-
> bool:0 aa-
> int:0 ---
> int:3 ---
> float:3fe0000000000000 ---
> none ---
> str: ---
> str:ab ---
> dtype ---
> int:1,int:2 ---
> int1 aa-
> int32 ---
> fp32 ---
> *fp32 ---
> bad ---
# device_assert
| none bool:1 int:1 int1 int32 bad
= a K int:1
> bool:1 aaaaa-
> bool:0 aaaaa-
> int:0 aaaaa-
> int:3 aaaaa-
> float:3fe0000000000000 aaaaa-
> none ------
> str: ------
> str:ab ------
> dtype ------
> int:1,int:2 ------
> int1 aaaaa-
> int32 aaaaa-
> fp32 aaaaa-
> *fp32 aaaaa-
> bad ------
# device_assert_debug
| none bool:1 int:1 int1 int32 bad
= a K int:1
> bool:1 aa-a--
> bool:0 aa-a--
> int:0 ------
> int:3 ------
> float:3fe0000000000000 ------
> none ------
> str: ------
> str:ab ------
> dtype ------
> int:1,int:2 ------
> int1 aa-a--
> int32 ------
> fp32 ------
> *fp32 ------
> bad ------
# assume
| value
= a K int:1
> bool:1 a
> bool:0 a
> int:0 -
> int:3 -
> float:3fe0000000000000 -
> none -
> str: -
> str:ab -
> dtype -
> int:1,int:2 -
> int1 a
> int32 -
> fp32 -
> *fp32 -
> bad -
"

end VeriTile.Tests.TypingRules
