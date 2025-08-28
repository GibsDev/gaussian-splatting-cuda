Please implement mask support for training using masking images that are stored in colmap format. Masks are black and white images representing a binary mask. Any value between black or white should be floored to black (0). White is the value that is acknowledged in the image, black is masked out and ignored for the loss calculation.

Masking in colmap works like this:

> Passing mask_path to a folder with image masks. For a given image, the corresponding mask must have the same sub-path below this root as the image has below image_path. The filename must be equal, aside from the added extension .png. For example, for an image image_path/abc/012.jpg, the mask would be mask_path/abc/012.jpg.png.

***Copied from from https://colmap.github.io/faq.html#mask-image-regions (2025-08-07).***

By default the mask path will be a sibling folder of the image folder called `masks`. Otherwise the mask path can be specified using the `--masks` option.

Masks should automatically be used if they are available, and there should be a message that indicates where the masks are located if they are going to be used. This message should appear at the start of the program where other configuration options are printed. Do not use emojis in the printed text.

Keep the implementation as minimal as possible! Keep it simple! Modify as little as possible to properly implement this feature.
