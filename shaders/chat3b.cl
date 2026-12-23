// The 3B's kernel set: the dense decoder (dense_decoder.cl) and everything else the app runs -- Parakeet speech to
// text, Chatterbox's T3 and S3Gen + HiFT.

#include "dense_decoder.cl"
#include "parakeet.cl"
#include "t3.cl"
#include "s3gen.cl"
