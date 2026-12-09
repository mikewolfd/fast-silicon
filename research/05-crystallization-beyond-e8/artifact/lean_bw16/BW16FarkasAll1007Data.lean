/-
  BW16FarkasAll1007Data.lean
  ==========================
  Master list concatenating all 10 verified BW₁₆ F_{v₁₂} Farkas shards (1,007 / 1,007 duals).
-/
import BW16FarkasShardDefs
import BW16FarkasNormals
import BW16FarkasS00
import BW16FarkasS01
import BW16FarkasS02
import BW16FarkasS03
import BW16FarkasS04
import BW16FarkasS05
import BW16FarkasS06
import BW16FarkasS07
import BW16FarkasS08
import BW16FarkasS09

open BW16Farkas BW16FarkasAll

namespace BW16FarkasAll

def bw16FarkasAll1007 : List FarkasCert :=
  bw16FarkasS00 ++ bw16FarkasS01 ++ bw16FarkasS02 ++ bw16FarkasS03 ++ bw16FarkasS04 ++ bw16FarkasS05 ++ bw16FarkasS06 ++ bw16FarkasS07 ++ bw16FarkasS08 ++ bw16FarkasS09

end BW16FarkasAll
