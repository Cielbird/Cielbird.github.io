+++
title = "Running Linux on a 2017 MacBook Pro"
description = "Set-up notes"
date = "2026-12-26"

[taxonomies]
tags=["linux"]


+++

I hope this journal will help many others repurpose their old 2015 MacBook Pros, hopefully with a 
little less struggle ! I did the same for a mid-2015 model, 
[check it out here](@/blog/zombiebook2015_bringup.md).

The laptop is a "Mid-2017 15-inch Macbook pro with Touchbar" (`MacBookPro14,3`). 
These are the steps I took to install Linux on it. I decided to go with **Ubuntu 24.04.5 LTS**.

> You can now find this in the "product name" in the following file after installing Linux: 
> `/sys/devices/virtual/dmi/id/product_name`.

## Keeping the original boot partition

macOS's original EFI boot partition (mounted on `/boot/efi`) is kept, since it contains the 
`APPLE` folder, which contains the firmware needed to make the camera and touchbar work. 
(supposedly)

MacOS can be reinstalled using Opt+Cmd+R on boot to go into Mac's recovery mode.

## Installing

Put *Ubuntu 24.04.5 LTS* on a USB using balenaEtcher.

Booted live session from USB by holding Option during boot.

Installer was crashing, so I used `Ubuntu (safe graphics)` in the menu.

No internet connection chosen.

Update the installer when prompted.

Manual partitionning :
- `nvme0n1p1` : MacOS original boot partition: leave unformatted.
Clear all other NVME partitions. Add the following new partitions:
- `nvme0n1p2` : `ext4` filesystem, mounted on `/`, 100GB
- `nvme0n1p3` : `ext4` filesystem, mounted on `/home`, all the remaining space
- `nvme0n1p4` : Swap, 16GB, same as RAM as rule of thumb

The `nvme0n` device is used for the bootloader: mounts `nvme0n1p1` on `/boot/efi`.

3rd party and media tool installed. I needed an Ethernet connection to get that.

Finish filling out installer information.

Boot into Ubuntu. The following don't work:
- Speakers
- WiFi
- Bluetooth (I think ?)
- Touchbar

## Update system

```sh
sudo apt update
sudo apt upgrade
```

Prompted to restart to finish updates, so that was done.

## WiFi

A temporary fix was to limit the TX power to 10dBm :
```sh
sudo iw dev wlp3s0 set txpower fixed 1000
```

A permanent fix was used, and involved defining the kernel's WiFi regdom setting :

```sh
$ cat /etc/modprobe.d/cfg80211.conf
options cfg80211 ieee80211_regdom=US
```

## iBridge fix

Ubuntu's `usbmuxd` rule disables the iBridge (`5ac/8600`). To fix it, override the rule:

```sh
sudo cp /lib/udev/rules.d/39-usbmuxd.rules /etc/udev/rules.d/
sudo nano /etc/udev/rules.d/39-usbmuxd.rules
```

Delete `|5ac/8600/*` from every line, save, then run:
```sh
sudo udevadm control --reload-rules
```

Reboot.

## Webcam

The webcam drivers can be found in the FacetimeHD project on GitHub.

A script to do all of this that (almost) works out the box can be found here: 
`https://gist.github.com/ukn/a2f85e3420ae7d0f64db2274a9bc106b`. I needed 
`sudo apt install git make curl build-essential` before, and I had to run 
`sudo modprobe facetimehd` myself afterward. 

I also added a config option to `uvcvideo` :
`echo "options uvcvideo quirks=0x100" | sudo tee /etc/modprobe.d/uvcvideo.conf`

Reboot required after that.

To test:
```sh
sudo apt install cheese
cheese
```

## Sound

```sh
sudo apt install wget make gcc linux-headers-generic
git clone https://github.com/davidjo/snd_hda_macbookpro.git
cd snd_hda_macbookpro/
sudo ./install.cirrus.driver.sh

# It will give you instructions to install package linux-source-XXXXX. Install it.
apt install linux-source-XXXXX

# Then re-run install script.
sudo ./install.cirrus.driver.sh

sudo reboot
```

Sound should work.

## Touchbar

Followed the instructions here : `https://github.com/Phennova/apple-touchbar-driver`, with minor 
changes due to using Ubuntu instead of Arch. 

`sudo apt install linux-headers-$(uname -r)` instead of using Arch's pacman.

After doing the scripts, I needed to change `/usr/bin/modprobe` to `/usr/sbin/modprobe` in the 
`/etc/systemd/system/apple-touchbar.service` file. Then, running the `systemctl start ...` command 
worked.

Feel free to reach out for questions or comments !
