"""Native image and latent handling owned by each video policy."""

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .images import CenterCropResize


def video_tensor(frames):
    return torch.from_numpy(np.stack(frames)).permute(3, 0, 1, 2)


def crop_latent(latent, box, output_hw, coordinate_hw=(1, 1)):
    b, channels, times, height, width = latent.shape
    h, w = output_hw
    x0, y0, x1, y1 = box
    coord_h, coord_w = coordinate_hw
    x = (torch.arange(w, device=latent.device, dtype=latent.dtype) + 0.5) / w
    y = (torch.arange(h, device=latent.device, dtype=latent.dtype) + 0.5) / h
    x = x0 / coord_w + x * (x1 - x0) / coord_w
    y = y0 / coord_h + y * (y1 - y0) / coord_h
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    grid = torch.stack((xx, yy), -1).mul(2).sub(1)[None].expand(b * times, -1, -1, -1)
    flat = latent.permute(0, 2, 1, 3, 4).reshape(b * times, channels, height, width)
    crop = F.grid_sample(flat, grid, align_corners=False, padding_mode="border")
    return crop.reshape(b, times, channels, h, w)


class VideoLayout:
    def encode(self, batch, encode_video):
        return self.assemble(
            [encode_video(video) for video in batch["video_window"].unbind(1)]
        )

    def compose_video(self, streams, times):
        return video_tensor(
            [
                np.asarray(
                    self.compose(
                        {
                            name: frames[t]
                            for name, frames in streams.items()
                            if frames is not None
                        }
                    )
                )
                for t in range(times)
            ]
        )


class VERALayout(VideoLayout):
    cameras = ("reference", "wrist", "wrist_2")
    size_hw = (128, 192)

    def prepare(self, streams, times):
        videos = []
        for name in self.cameras:
            frames = streams.get(name)
            if frames is None:
                video = torch.zeros(3, times, *self.size_hw)
            else:
                rgb = video_tensor(frames).permute(1, 0, 2, 3).float() / 255
                video = CenterCropResize().resize(rgb, self.size_hw).permute(1, 0, 2, 3)
            videos.append(video)
        return torch.stack(videos)

    def assemble(self, encoded):
        return torch.cat([z.permute(0, 2, 1, 3, 4) for z in encoded], dim=1)

    def camera_major(self, latents, camera_order, selected_cameras):
        tiles = latents.chunk(len(camera_order), dim=-1)
        return torch.cat(
            [
                tiles[camera_order.index(name)].permute(0, 2, 1, 3, 4)
                for name in selected_cameras
            ],
            dim=1,
        )

    def probe_images(self, batch, size_hw):
        return (
            batch["video_window"][:, :, :, batch["anchor_indices"]]
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(1, 2)
        )


class VPP2Layout(VideoLayout):
    cameras = ("wrist", "wrist_2")
    output_hw = (240, 416)
    boxes = {
        "reference": (0, 0, 320, 240),
        "wrist": (320, 0, 440, 120),
        "wrist_2": (320, 120, 440, 240),
    }

    def compose(self, images):
        canvas = Image.new("RGB", (440, 240))
        for name, box in self.boxes.items():
            image = images.get(name)
            if image is None:
                continue
            image = Image.fromarray(np.asarray(image, dtype=np.uint8))
            if name == "reference":
                w, h = image.size
                cw, ch = min(w, h * 4 / 3), min(h, w / (4 / 3))
                left, top = (w - cw) / 2, (h - ch) / 2
                image = image.crop((left, top, left + cw, top + ch))
            image = image.resize(
                (box[2] - box[0], box[3] - box[1]), Image.Resampling.BICUBIC
            )
            canvas.paste(image, box[:2])
        return canvas.resize(self.output_hw[::-1], Image.Resampling.BICUBIC)

    def split(self, image):
        canvas = image.resize((440, 240), Image.Resampling.BICUBIC)
        return {name: canvas.crop(box) for name, box in self.boxes.items()}

    def prepare(self, streams, times):
        return self.compose_video(streams, times)[None]

    def wrist_latents(self, latent, names, output_hw=(15, 14)):
        boxes = {"wrist": (320 / 440, 0, 1, 0.5), "wrist_2": (320 / 440, 0.5, 1, 1)}
        return torch.cat(
            [crop_latent(latent, boxes[name], output_hw) for name in names], dim=1
        )

    def assemble(self, encoded):
        return self.wrist_latents(encoded[0], self.cameras)

    def camera_major(self, latents, camera_order, selected_cameras):
        return self.wrist_latents(latents, selected_cameras)

    def probe_images(self, batch, size_hw):
        video = batch["video_window"][:, 0, :, batch["anchor_indices"]].float() / 255
        return self.wrist_latents(video, self.cameras, size_hw)


class Cosmos3NanoLayout(VideoLayout):
    cameras = ("wrist", "wrist_2")
    output_hw = (544, 736)
    boxes = {
        "wrist": (0, 0, 640, 360),
        "reference": (0, 360, 320, 540),
        "reference_2": (320, 360, 640, 540),
    }

    @staticmethod
    def resize(image, size_hw):
        tensor = torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1)
        return F.interpolate(
            tensor[None].float(), size_hw, mode="bilinear", align_corners=False
        )[0].to(torch.uint8)

    def compose(self, images):
        wrist = np.asarray(images["wrist"])
        h, w = wrist.shape[:2]
        half_size = (h // 2, w // 2)
        external = [
            (
                torch.zeros(3, *half_size, dtype=torch.uint8)
                if images.get(name) is None
                else self.resize(images[name], half_size)
            )
            for name in ("reference", "reference_2")
        ]
        top = torch.from_numpy(np.array(wrist, copy=True)).permute(2, 0, 1)
        canvas = torch.cat((top, torch.cat(external, dim=2)), dim=1)
        canvas = F.interpolate(
            canvas[None].float(), (540, 640), mode="bilinear", align_corners=False
        )[0].to(torch.uint8)
        canvas = F.pad(canvas.float(), (0, 96, 0, 4), mode="reflect").to(torch.uint8)
        return Image.fromarray(canvas.permute(1, 2, 0).numpy())

    def split(self, image):
        return {name: image.crop(box) for name, box in self.boxes.items()}

    def prepare(self, streams, times):
        videos = []
        for name in self.cameras:
            target = streams.get(name)
            if target is None:
                video = torch.zeros(3, times, *self.output_hw, dtype=torch.uint8)
            else:
                video = self.compose_video({**streams, "wrist": target}, times)
            videos.append(video)
        return torch.stack(videos)

    def wrist_latents(self, latent):
        # The native decoder can remove padding from its latent canvas.
        latent = F.pad(latent, (0, 46 - latent.shape[-1], 0, 34 - latent.shape[-2]))
        return crop_latent(
            latent.float(), self.boxes["wrist"], (23, 40), self.output_hw
        )

    def encode(self, batch, encode_video):
        videos = batch["video_window"]
        b, cameras = videos.shape[:2]
        items = (batch["camera_slots"] > 0).nonzero().tolist()
        crops = [self.wrist_latents(encode_video(videos[i, c][None])) for i, c in items]
        result = crops[0].new_zeros(b, cameras, *crops[0].shape[1:])
        for (i, c), crop in zip(items, crops):
            result[i, c] = crop[0]
        return result.flatten(1, 2)

    def camera_major(self, latents, camera_order, selected_cameras):
        return self.wrist_latents(latents)

    def probe_images(self, batch, size_hw):
        video = batch["video_window"][:, :, :, batch["anchor_indices"], :360, :640]
        b, c, ch, t, h, w = video.shape
        images = video.permute(0, 1, 3, 2, 4, 5).reshape(-1, ch, h, w).float() / 255
        return F.interpolate(images, size_hw, mode="area").reshape(
            b, c * t, ch, *size_hw
        )
